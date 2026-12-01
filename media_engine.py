import base64
import json
import math
import os
import random
import re
import subprocess
import cv2
import numpy as np
import requests
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_WHISPER_MODEL = None


def run_ffmpeg(cmd: list, step: str):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "")[-650:]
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


def _get_whisper_model() -> WhisperModel:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        try:
            print("[Whisper] Loading Faster-Whisper base.en model (CPU int8)...")
            _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
        except Exception as e:
            print(f"[Whisper] base.en fallback to tiny.en ({str(e)[:100]})")
            _WHISPER_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


# ==============================================================================
# 1. طبقة العبور إلى يوتيوب عبر خوادم Cobalt الوسيطة + Piped/Invidious + InnerTube
# ==============================================================================
def resolve_cobalt_stream_url(youtube_url: str, audio_only: bool = False) -> str:
    """
    يرسل رابط الفيديو إلى مجموعة خوادم Cobalt الوسيطة خارج نطاق عناوين GitHub السحابية
    للحصول على رابط بث MP4/Audio مباشر بدون كوكيز.
    """
    instances = list(config.COBALT_INSTANCES)
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": config.HTTP_USER_AGENT,
    }
    payload = {
        "url": youtube_url,
        "videoQuality": "1080",
        "downloadMode": "audio" if audio_only else "auto",
        "filenameStyle": "basic",
    }

    for base in instances:
        try:
            resp = requests.post(f"{base}/", headers=headers, json=payload, timeout=18)
            if resp.status_code != 200:
                continue
            data = resp.json()
            status = str(data.get("status") or "").lower()
            if status in ("tunnel", "redirect") and data.get("url"):
                print(f"[Cobalt] Resolved {'audio' if audio_only else 'HD video'} stream via {base}")
                return str(data["url"])
            if status == "picker" and isinstance(data.get("picker"), list) and data["picker"]:
                first_u = data["picker"][0].get("url")
                if first_u:
                    print(f"[Cobalt] Resolved picker stream via {base}")
                    return str(first_u)
        except Exception:
            continue

    return ""


def _resolve_piped_invidious_hd_streams(video_id: str) -> tuple:
    """مسار احتياطي يجلب رابط الفيديو HD + رابط الصوت المباشر من Piped أو Invidious."""
    headers = {"User-Agent": config.HTTP_USER_AGENT}

    piped_nodes = list(config.PIPED_INSTANCES)
    random.shuffle(piped_nodes)
    for base in piped_nodes[:3]:
        try:
            r = requests.get(f"{base}/streams/{video_id}", headers=headers, timeout=14)
            if r.status_code != 200:
                continue
            data = r.json()
            v_streams = [
                s for s in (data.get("videoStreams") or [])
                if isinstance(s, dict) and s.get("url") and not s.get("videoOnly", True)
            ]
            if v_streams:
                v_streams.sort(key=lambda x: int(x.get("height") or 0), reverse=True)
                return v_streams[0]["url"], ""

            v_only = [
                s for s in (data.get("videoStreams") or [])
                if isinstance(s, dict) and s.get("url")
            ]
            a_only = [
                s for s in (data.get("audioStreams") or [])
                if isinstance(s, dict) and s.get("url")
            ]
            if v_only and a_only:
                v_only.sort(key=lambda x: int(x.get("height") or 0), reverse=True)
                return v_only[0]["url"], a_only[0]["url"]
        except Exception:
            continue

    return "", ""


def _fmt_hms(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def download_comedy_clip_segment(episode: dict, work_dir: str) -> tuple:
    """
    يحمّل اللقطة المختارة فقط بدقة HD عبر:
    1. Cobalt Relay Pool (قصّ فوري للثواني المختارة عبر HTTP Stream أو تحميل الملف)
    2. Piped / Invidious Direct Streams
    3. yt-dlp InnerTube (tv / visionos / mweb)
    """
    video_id = episode["source_video_id"]
    youtube_url = episode["source_url"]
    c_start = float(episode["clip_start"])
    c_end = float(episode["clip_end"])
    c_dur = max(12.0, c_end - c_start)
    out_path = os.path.join(work_dir, "downloaded_segment.mp4")

    # 1. المسار الأساسي: Cobalt Relay Pool
    cobalt_url = resolve_cobalt_stream_url(youtube_url, audio_only=False)
    if cobalt_url:
        try:
            print(f"[Download] Streaming clip ({c_start:.1f}s - {c_end:.1f}s) from Cobalt relay...")
            run_ffmpeg([
                "ffmpeg", "-y",
                "-user_agent", config.HTTP_USER_AGENT,
                "-ss", f"{c_start:.2f}",
                "-i", cobalt_url,
                "-t", f"{c_dur + 1.0:.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                out_path,
            ], "stream_cobalt_segment")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 120_000:
                print(f"[Download] SUCCESS via Cobalt stream ({os.path.getsize(out_path) // 1024} KB)")
                return out_path, False
        except Exception as e:
            print(f"[Download] Cobalt direct seek note ({str(e)[:110]}); downloading full Cobalt file...")

        # تنزيل الملف من Cobalt ثم القص محلياً
        raw_cobalt = os.path.join(work_dir, "raw_cobalt_full.mp4")
        try:
            with requests.get(
                cobalt_url,
                stream=True,
                timeout=90,
                headers={"User-Agent": config.HTTP_USER_AGENT},
            ) as r:
                r.raise_for_status()
                written = 0
                with open(raw_cobalt, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if written > 180_000_000:
                                break
            if os.path.exists(raw_cobalt) and os.path.getsize(raw_cobalt) > 120_000:
                print(f"[Download] Downloaded Cobalt MP4 ({os.path.getsize(raw_cobalt) // 1024} KB); will trim locally.")
                return raw_cobalt, True
        except Exception as e:
            print(f"[Download] Cobalt file download note: {str(e)[:110]}")

    # 2. المسار الاحتياطي الأول: Piped Direct Streams
    v_url, a_url = _resolve_piped_invidious_hd_streams(video_id)
    if v_url:
        try:
            if a_url:
                run_ffmpeg([
                    "ffmpeg", "-y",
                    "-user_agent", config.HTTP_USER_AGENT,
                    "-ss", f"{c_start:.2f}", "-i", v_url,
                    "-ss", f"{c_start:.2f}", "-i", a_url,
                    "-t", f"{c_dur + 1.0:.2f}",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                    out_path,
                ], "stream_piped_av")
            else:
                run_ffmpeg([
                    "ffmpeg", "-y",
                    "-user_agent", config.HTTP_USER_AGENT,
                    "-ss", f"{c_start:.2f}", "-i", v_url,
                    "-t", f"{c_dur + 1.0:.2f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                    out_path,
                ], "stream_piped_muxed")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 120_000:
                print("[Download] SUCCESS via Piped relay stream.")
                return out_path, False
        except Exception as e:
            print(f"[Download] Piped stream note: {str(e)[:110]}")

    # 3. المسار الاحتياطي الثاني: yt-dlp InnerTube (tv / visionos / mweb)
    section_spec = f"*{_fmt_hms(c_start)}-{_fmt_hms(c_end)}"
    for client in ("tv", "visionos", "mweb"):
        if os.path.exists(out_path):
            os.remove(out_path)
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "--download-sections", section_spec,
            "--force-keyframes-at-cuts",
            "--extractor-args", f"youtube:player_client={client}",
            "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", out_path,
            youtube_url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=110)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 120_000:
                actual_dur = get_media_duration(out_path)
                needs_trim = actual_dur > (c_dur + 8.0)
                print(f"[Download] SUCCESS via InnerTube ({client})")
                return out_path, needs_trim
        except Exception:
            pass

    raise RuntimeError(f"All download relays (Cobalt, Piped, InnerTube) failed for {youtube_url}.")


def prepare_clean_clip_and_audio(
    raw_video_path: str,
    needs_local_trim: bool,
    clip_start: float,
    clip_duration: float,
    work_dir: str,
) -> tuple:
    norm_video = os.path.join(work_dir, "clip_30fps.mp4")
    audio_master = os.path.join(work_dir, "audio_norm_master.wav")
    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")

    seek_args = ["-ss", f"{clip_start:.2f}"] if needs_local_trim else []
    target_t = min(clip_duration, config.MAX_DURATION - 1.0)

    run_ffmpeg([
        "ffmpeg", "-y",
        *seek_args,
        "-i", raw_video_path,
        "-t", f"{target_t:.3f}",
        "-vf", f"fps={config.FPS},format=yuv420p,setsar=1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", str(config.FPS),
        "-an",
        norm_video,
    ], "normalize_source_video_30fps")

    actual_dur = get_media_duration(norm_video)

    run_ffmpeg([
        "ffmpeg", "-y",
        *seek_args,
        "-i", raw_video_path,
        "-t", f"{actual_dur:.3f}",
        "-vn",
        "-af", f"highpass=f=70,loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=10",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        audio_master,
    ], "extract_normalize_real_audio")

    run_ffmpeg([
        "ffmpeg", "-y",
        "-i", audio_master,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], "extract_whisper_wav")

    print(f"[Media] Prepared clean 30fps clip ({actual_dur:.2f}s) + real audio normalized to {config.TARGET_LUFS} LUFS")
    return norm_video, audio_master, audio_whisper, actual_dur


# ==============================================================================
# 2. تتبّع الوجه الناعم والتحويل العمودي 9:16 عبر OpenCV + تقريب خاطف عند النكتة
# ==============================================================================
def reframe_video_face_track(
    src_30fps_mp4: str,
    out_vertical_mp4: str,
    punchline_rel_sec: float,
    work_dir: str,
) -> dict:
    cap = cv2.VideoCapture(src_30fps_mp4)
    if not cap.isOpened():
        raise RuntimeError("OpenCV failed to open normalized 30fps video.")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if src_w < 160 or src_h < 160:
        cap.release()
        raise RuntimeError(f"Invalid source dimensions: {src_w}x{src_h}")

    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    target_ar = W / float(H)
    src_ar = src_w / float(src_h)

    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None
    if face_cascade is not None and face_cascade.empty():
        face_cascade = None

    if src_ar > target_ar:
        base_crop_h = float(src_h)
        base_crop_w = base_crop_h * target_ar
    else:
        base_crop_w = float(src_w)
        base_crop_h = base_crop_w / target_ar

    center_x = src_w / 2.0
    center_y = src_h / 2.0
    target_x = center_x
    target_y = center_y
    frames_since_face = 999
    faces_detected_count = 0
    frame_idx = 0

    ffmpeg_log = os.path.join(work_dir, "reframe_ffmpeg.log")
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(config.FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-r", str(config.FPS),
        "-an",
        out_vertical_mp4,
    ]

    with open(ffmpeg_log, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_f)
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if face_cascade is not None and src_ar > 0.75 and (frame_idx % 5 == 0):
                    scale_det = min(1.0, 360.0 / float(src_w))
                    small = cv2.resize(
                        frame,
                        (max(64, int(src_w * scale_det)), max(64, int(src_h * scale_det))),
                        interpolation=cv2.INTER_AREA,
                    )
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(
                        gray, scaleFactor=1.12, minNeighbors=5, minSize=(26, 26)
                    )
                    if len(faces) > 0:
                        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                        det_cx = (fx + fw * 0.5) / scale_det
                        det_cy = (fy + fh * 0.45) / scale_det
                        target_x = det_cx
                        target_y = src_h * 0.48 + (det_cy - src_h * 0.48) * 0.35
                        frames_since_face = 0
                        faces_detected_count += 1
                    else:
                        frames_since_face += 5
                        if frames_since_face > 45:
                            target_x = src_w / 2.0
                            target_y = src_h / 2.0

                alpha = 0.08 if frames_since_face < 45 else 0.03
                center_x += (target_x - center_x) * alpha
                center_y += (target_y - center_y) * alpha

                t_sec = frame_idx / float(config.FPS)
                zoom = 1.0
                z_start = max(1.0, punchline_rel_sec - 0.35)
                z_end = punchline_rel_sec + 2.6
                if z_start <= t_sec <= z_end:
                    prog = (t_sec - z_start) / max(0.1, (z_end - z_start))
                    zoom = 1.0 + 0.14 * math.sin(math.pi * prog)

                cw = max(120.0, min(float(src_w), base_crop_w / zoom))
                ch = max(120.0, min(float(src_h), base_crop_h / zoom))

                x0 = int(round(center_x - cw / 2.0))
                y0 = int(round(center_y - ch / 2.0))
                x0 = max(0, min(src_w - int(round(cw)), x0))
                y0 = max(0, min(src_h - int(round(ch)), y0))
                x1 = min(src_w, x0 + int(round(cw)))
                y1 = min(src_h, y0 + int(round(ch)))

                crop = frame[y0:y1, x0:x1]
                out_frame = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
                proc.stdin.write(out_frame.tobytes())
                frame_idx += 1

            proc.stdin.close()
            ret = proc.wait()
        finally:
            cap.release()
            if proc.poll() is None:
                proc.kill()

    if ret != 0 or not os.path.exists(out_vertical_mp4):
        err_txt = ""
        if os.path.exists(ffmpeg_log):
            with open(ffmpeg_log, "r", encoding="utf-8", errors="ignore") as f:
                err_txt = f.read()[-500:]
        raise RuntimeError(f"Face-track reframe FFmpeg pipe failed (code={ret}):\n{err_txt}")

    print(
        f"[FaceTrack] Reframed {frame_idx} frames ({src_w}x{src_h} -> {W}x{H}) | "
        f"Face detections={faces_detected_count} | Punchline zoom at {punchline_rel_sec:.1f}s"
    )
    return {"frames_rendered": frame_idx, "face_detections": faces_detected_count}


# ==============================================================================
# 3. تفريغ الكلمات وتوليد الترجمة التفاعلية (Faster-Whisper -> Dynamic ASS)
# ==============================================================================
def transcribe_words(wav_16k_path: str) -> list:
    model = _get_whisper_model()
    segments, _ = model.transcribe(wav_16k_path, language="en", word_timestamps=True, vad_filter=False)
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


def generate_dynamic_ass(wav_16k_path: str, ass_path: str) -> list:
    words = transcribe_words(wav_16k_path)
    if len(words) < 16:
        raise RuntimeError(f"Faster-Whisper detected too few spoken words ({len(words)}).")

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
        "Style: CapStyle,DejaVu Sans,76,&H00FFFFFF,&H0000FFFF,&H00000000,&H88000000,"
        "-1,0,0,0,100,100,0,0,1,7,3,2,70,70,420,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = [header]
    chunk_size = 3
    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        for active_idx, (_, w_start, w_end) in enumerate(chunk):
            if active_idx + 1 < len(chunk):
                seg_end = max(w_end, chunk[active_idx + 1][1])
            else:
                seg_end = w_end + 0.08
            if seg_end <= w_start:
                seg_end = w_start + 0.08

            rendered_tokens = []
            for j, (tok, _, _) in enumerate(chunk):
                clean_tok = _escape_ass(tok).upper()
                if not clean_tok:
                    continue
                if j == active_idx:
                    rendered_tokens.append(
                        f"{{\\c&H0000EAFF&\\t(0,65,\\fscx112\\fscy112)\\t(65,135,\\fscx100\\fscy100)}}"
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

    print(f"[Captions] Generated word-by-word ASS captions ({len(words)} words)")
    return words


# ==============================================================================
# 4. طبقة الهوك العلوي وشارة إسناد المصدر القانوني (CC BY) بـ Pillow
# ==============================================================================
def _load_bold_font(size: int) -> ImageFont.FreeTypeFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), test, font=font)
        if bb[2] - bb[0] <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines or [text]


def render_top_hook_and_credit_png(out_png: str, hook_banner: str, source_channel: str):
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    hook_font = _load_bold_font(46)
    hook_lines = _wrap_text(draw, hook_banner.strip(), hook_font, max_w=850)[:2]
    lh = 60
    box_h = len(hook_lines) * lh + 38
    box_w = 920
    bx0 = (W - box_w) // 2
    by0 = 148
    bx1 = bx0 + box_w
    by1 = by0 + box_h

    draw.rounded_rectangle([bx0 + 6, by0 + 8, bx1 + 6, by1 + 8], radius=26, fill=(0, 0, 0, 115))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=26, fill=(255, 255, 255, 240))

    ty = by0 + 19
    for ln in hook_lines:
        bb = draw.textbbox((0, 0), ln, font=hook_font)
        tw = bb[2] - bb[0]
        draw.text(((W - tw) // 2, ty), ln, font=hook_font, fill=(18, 20, 26, 255))
        ty += lh

    clean_ch = re.sub(r"[^A-Za-z0-9\s_\-\.&]", "", str(source_channel or "Creator")).strip()[:26] or "Creator"
    credit_txt = f"CC BY: {clean_ch}"
    cr_font = _load_bold_font(26)
    bb = draw.textbbox((0, 0), credit_txt, font=cr_font)
    cw, ch = bb[2] - bb[0], bb[3] - bb[1]
    px0 = (W - (cw + 36)) // 2
    py0 = by1 + 14
    draw.rounded_rectangle([px0, py0, px0 + cw + 36, py0 + ch + 18], radius=16, fill=(12, 14, 20, 165))
    draw.text((px0 + 18, py0 + 7), credit_txt, font=cr_font, fill=(225, 230, 240, 235))

    img.save(out_png, format="PNG")


# ==============================================================================
# 5. الطبقة السادسة من السكانار: المراجعة البصرية النهائية بـ Groq Vision
# ==============================================================================
def verify_final_contact_sheet(grid_jpg_bytes: bytes, episode: dict) -> tuple:
    if not config.GROQ_API_KEY or not config.GROQ_VISION_MODELS:
        return True, {"vision_final": "skipped_no_vision_model"}

    b64 = base64.b64encode(grid_jpg_bytes).decode("ascii")
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    prompt = (
        "You are the Final Release QA Auditor for a viral real-life comedy YouTube Shorts channel.\n"
        f"Title: '{episode.get('title')}' | Top Hook: '{episode.get('hook_banner')}'.\n"
        "This 3x2 contact sheet shows 6 frames from our FINAL rendered vertical comedy clip.\n"
        "Reject (approved=false) ONLY for fatal visual/monetization defects:\n"
        "1. Broken/corrupted video, solid black frames, or extreme distortion.\n"
        "2. Huge ugly overlapping text, giant third-party watermarks, or unreadable broken captions.\n"
        "3. Explicit, graphic, violent, or unsafe imagery that violates YouTube monetization rules.\n"
        "Note: Real stand-up comedy/podcast footage cropped vertically with a clean white top hook card, small CC attribution pill, and bold yellow/white bottom captions is EXPECTED and GOOD.\n"
        "Return ONLY JSON:\n"
        '{"approved": true or false, "quality_score": 1-10, "reason": "short 12-word verdict"}'
    )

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
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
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
                    res = json.loads(txt[s:e + 1])
                    approved = bool(res.get("approved", True))
                    score = int(res.get("quality_score") or 8)
                    reason = str(res.get("reason", "clean"))
                    if not approved or score < 6:
                        return False, f"Final Vision Audit blocked release (score={score}/10): {reason}"
                    return True, {"vision_final_score": score, "vision_final_note": reason}
            else:
                print(f"[Vision] {model_name} HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"[Vision] {model_name} error: {str(e)[:120]}")

    return True, {"vision_final": "skipped_rate_limit"}
