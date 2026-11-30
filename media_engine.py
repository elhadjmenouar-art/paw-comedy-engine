import base64
import glob
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import wave
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
PIXABAY_VIDEO_URL = "https://pixabay.com/api/videos/"
PIXABAY_IMAGE_URL = "https://pixabay.com/api/"
PEXELS_VIDEO_URL = "https://api.pexels.com/videos/search"

_PIXABAY_VID_CACHE = {}
_PIXABAY_IMG_CACHE = {}
_PEXELS_VID_CACHE = {}
_USED_PX_CHROMA_IDS = set()
_YT_DL_FAIL_COUNT = 0
_YT_BLOCKED_THIS_RUN = False

ANIMAL_TAG_BLOCKLIST = (
    "cat", "kitten", "dog", "puppy", "tiger", "leopard", "lion", "cheetah",
    "panther", "animal", "pet", "wildlife", "bird", "horse", "monkey", "fox",
)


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


def has_audio_stream(path: str) -> bool:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
    )
    return "audio" in (res.stdout or "").lower()


# ==============================================================================
# 1. سكانار الرؤية الذكي عبر Groq Vision (فحص الكروما + الخلفية + الفيديو النهائي)
# ==============================================================================
def _call_groq_vision_json(image_bytes: bytes, prompt: str) -> dict:
    if not config.GROQ_API_KEY or not config.GROQ_VISION_MODELS:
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
            else:
                print(f"[Vision] {model_name} HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"[Vision] {model_name} error: {str(e)[:120]}")

    return {"skipped": True}


def verify_greenscreen_cat_vision(frame_bgr: np.ndarray, emotion: str) -> tuple:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 480.0 / max(1, max(h, w)))
    if scale < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return True, "Encoding skipped"

    prompt = (
        f"You are inspecting a candidate green-screen cat meme clip for emotion '{emotion}'.\n"
        "Return ONLY JSON:\n"
        '{"approved": true or false, "has_cat": true or false, "has_green_screen": true or false, "has_heavy_text": true or false, "reason": "short reason"}\n'
        "Approve ONLY if there is clearly a cat/animal meme over a solid green screen background without big distracting text covering the cat."
    )
    res = _call_groq_vision_json(buf.tobytes(), prompt)
    if res.get("skipped"):
        return True, "Vision skipped (OpenCV chroma verified)"

    if not res.get("approved", False) or not res.get("has_cat", True) or not res.get("has_green_screen", True):
        return False, f"Vision rejected green-screen clip ({res.get('reason', 'invalid')})"
    if res.get("has_heavy_text", False):
        return False, f"Vision rejected heavy text overlay ({res.get('reason', 'text')})"
    return True, str(res.get("reason", "clean cat green screen"))


def verify_background_vision(frame_bgr: np.ndarray, theme: str) -> tuple:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 480.0 / max(1, max(h, w)))
    if scale < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        return True, "Encoding skipped"

    prompt = (
        f"Inspect this background scene for a human everyday comedy skit about: '{theme}'.\n"
        "Return ONLY JSON:\n"
        '{"approved": true or false, "has_stray_animal": true or false, "has_watermark": true or false, "reason": "short reason"}\n'
        "Reject (approved=false) if there is any stray cat/dog/wild animal in the background, big text/watermark, or totally broken visuals."
    )
    res = _call_groq_vision_json(buf.tobytes(), prompt)
    if res.get("skipped"):
        return True, "Vision skipped"
    if not res.get("approved", True) or res.get("has_stray_animal", False) or res.get("has_watermark", False):
        return False, f"Background rejected ({res.get('reason', 'unsuitable')})"
    return True, str(res.get("reason", "clean background"))


def verify_final_contact_sheet(grid_jpg_bytes: bytes, episode: dict) -> tuple:
    """الطبقة السادسة من السكانار: مراجعة شبكة 6 لقطات من الفيديو النهائي قبل الاعتماد."""
    prompt = (
        "You are the Final Release QA Auditor for a viral 'POV Cat Memes' YouTube Shorts channel.\n"
        f"Title: '{episode.get('title')}' | Top Banner: '{episode.get('pov_banner')}'.\n"
        "This 3x2 contact sheet shows 6 frames from our FINAL rendered Short.\n"
        "Check ONLY for release-blocking defects:\n"
        "1. Broken green screen (big bright green rectangle around the cats that failed chroma keying).\n"
        "2. Unreadable, cut-off, or badly overlapping text.\n"
        "3. Missing cats, solid black frames, or corrupted video.\n"
        "Note: Animated meme cats composited cleanly over a slightly blurred room/office background with a top POV card, role pills, and bold bottom captions is the INTENDED viral format.\n"
        "Return ONLY JSON:\n"
        '{"approved": true or false, "quality_score": 1-10, "reason": "short 12-word verdict"}'
    )
    res = _call_groq_vision_json(grid_jpg_bytes, prompt)
    if res.get("skipped"):
        return True, {"vision_final": "skipped_no_vision_model"}

    approved = bool(res.get("approved", True))
    score = int(res.get("quality_score") or 8)
    reason = str(res.get("reason", "clean"))
    if not approved or score < 6:
        return False, f"Final Vision Audit blocked release (score={score}/10): {reason}"
    return True, {"vision_final_score": score, "vision_final_note": reason}


# ==============================================================================
# 2. تحليل الكروما تلقائياً (Auto-Sample Green + Bounding Box للقط + أفضل نافذة حركة)
# ==============================================================================
def analyze_greenscreen_clip(video_path: str) -> tuple:
    """
    يفحص مقطع الكروما الخضراء بدقة:
    - يتحقق أن الخلفية فعلاً كروما خضراء قابلة للعزل.
    - يقيس لون الأخضر الدقيق (Hex) تلقائياً من حواف المقطع.
    - يحسب صندوق القص (Bounding Box) حول جسم القط فقط حتى يظهر بحجم كبير وممتاز.
    - يحدد أفضل نقطة بداية تحتوي على حركة حقيقية.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV cannot open green-screen clip.", None

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        src_dur = n_frames / max(1.0, fps)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if src_dur < 1.1 or src_w < 240 or src_h < 240:
            return False, f"Clip too short or tiny ({src_w}x{src_h}, {src_dur:.1f}s).", None

        scan_end = min(src_dur - 0.1, 12.0)
        step = max(0.30, scan_end / 14.0)
        green_bgr_samples = []
        border_green_ratios = []
        overall_green_ratios = []
        fg_boxes = []
        motion_scores = []
        times = []
        rep_frame = None
        prev_gray = None

        t = min(0.25, scan_end * 0.1)
        while t <= scan_end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                t += step
                continue

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            g_mask = (
                (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90)
                & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 55)
            )
            overall_ratio = float(np.mean(g_mask))
            overall_green_ratios.append(overall_ratio)

            bw = max(8, src_w // 12)
            bh = max(8, src_h // 12)
            border_mask = np.zeros((src_h, src_w), dtype=bool)
            border_mask[:bh, :] = True
            border_mask[-bh:, :] = True
            border_mask[:, :bw] = True
            border_mask[:, -bw:] = True
            border_green = g_mask & border_mask
            b_ratio = float(np.sum(border_green)) / max(1.0, float(np.sum(border_mask)))
            border_green_ratios.append(b_ratio)

            if np.any(border_green):
                pts = frame[border_green]
                if len(pts) > 50:
                    idx_sample = np.linspace(0, len(pts) - 1, min(400, len(pts)), dtype=int)
                    green_bgr_samples.append(pts[idx_sample])

            fg_mask = (~g_mask).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            ys, xs = np.where(fg_mask > 0)
            if len(xs) > (src_w * src_h * 0.015):
                x0 = int(np.percentile(xs, 1.5))
                x1 = int(np.percentile(xs, 98.5))
                y0 = int(np.percentile(ys, 1.5))
                y1 = int(np.percentile(ys, 98.5))
                fg_boxes.append((x0, y0, x1, y1))
                if rep_frame is None and overall_ratio >= 0.22:
                    rep_frame = frame.copy()

            small_gray = cv2.cvtColor(cv2.resize(frame, (240, 135)), cv2.COLOR_BGR2GRAY)
            mot = float(np.mean(cv2.absdiff(small_gray, prev_gray))) if prev_gray is not None else 0.0
            prev_gray = small_gray
            motion_scores.append(mot)
            times.append(t)
            t += step

        if len(overall_green_ratios) < 3 or not green_bgr_samples:
            return False, "No green-screen border pixels found.", None

        med_overall = float(np.median(overall_green_ratios))
        med_border = float(np.median(border_green_ratios))
        if med_border < 0.42 or med_overall < 0.18 or med_overall > 0.94:
            return (
                False,
                f"Not a clean green screen (border_green={med_border:.2f}, total_green={med_overall:.2f}).",
                None,
            )

        if not fg_boxes:
            return False, "No visible foreground subject over green screen.", None

        all_g = np.vstack(green_bgr_samples)
        med_b, med_g, med_r = [int(round(v)) for v in np.median(all_g, axis=0)]
        hex_color = f"0x{med_r:02X}{med_g:02X}{med_b:02X}"

        bx0 = min(b[0] for b in fg_boxes)
        by0 = min(b[1] for b in fg_boxes)
        bx1 = max(b[2] for b in fg_boxes)
        by1 = max(b[3] for b in fg_boxes)
        pad_x = max(14, int((bx1 - bx0) * 0.10))
        pad_y = max(14, int((by1 - by0) * 0.10))

        cx = max(0, bx0 - pad_x)
        cy = max(0, by0 - pad_y)
        cw = min(src_w - cx, (bx1 - bx0) + 2 * pad_x)
        ch = min(src_h - cy, (by1 - by0) + 2 * pad_y)
        cw = max(64, cw - (cw % 2))
        ch = max(64, ch - (ch % 2))
        if cx + cw > src_w:
            cx = max(0, src_w - cw)
        if cy + ch > src_h:
            cy = max(0, src_h - ch)

        best_start = 0.0
        if len(motion_scores) > 2:
            best_i = int(np.argmax(motion_scores[1:])) + 1
            best_start = max(0.0, times[best_i] - 0.5)
            if src_dur > 4.5:
                best_start = min(best_start, max(0.0, src_dur - 4.2))
            else:
                best_start = 0.0

        meta = {
            "path": video_path,
            "src_w": src_w,
            "src_h": src_h,
            "src_dur": round(src_dur, 2),
            "hex_color": hex_color,
            "similarity": 0.26,
            "blend": 0.08,
            "crop_x": int(cx),
            "crop_y": int(cy),
            "crop_w": int(cw),
            "crop_h": int(ch),
            "best_start": round(best_start, 2),
            "border_green": round(med_border, 2),
            "rep_frame": rep_frame,
        }
        return True, f"hex={hex_color}, crop={cw}x{ch}, green={med_border:.2f}", meta
    finally:
        cap.release()


# ==============================================================================
# 3. محرك جلب وتخزين ميمز القطط بالكروما الخضراء (Cache -> yt-dlp -> Pixabay)
# ==============================================================================
def _download_file(url: str, out_path: str):
    with requests.get(url, stream=True, timeout=45, headers={"User-Agent": "PawComedyEngine/3.1"}) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 40_000:
        raise RuntimeError("Downloaded file too small or invalid.")


def _ytdlp_search_candidates(query: str, limit: int = 4) -> list:
    if _YT_BLOCKED_THIS_RUN:
        return []
    urls = []
    try:
        res = subprocess.run(
            [
                "yt-dlp",
                "--flat-playlist",
                "--dump-json",
                "--no-warnings",
                f"ytsearch{limit}:{query}",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    dur = float(item.get("duration") or 0.0)
                    vid_id = item.get("id")
                    title = str(item.get("title") or "").lower()
                    if vid_id and (dur == 0.0 or 1.8 <= dur <= 28.0):
                        if "compilation" in title or "1 hour" in title:
                            continue
                        urls.append((f"https://www.youtube.com/watch?v={vid_id}", title))
                except Exception:
                    continue
    except Exception as e:
        print(f"[ChromaFetch] yt-dlp search skipped for '{query}': {str(e)[:120]}")
    return urls


def _ytdlp_download_clip(video_url: str, out_path: str) -> bool:
    """يجرب عملاء yt-dlp ويكتشف حظر خوادم GitHub مبكراً لتوفير الدقائق."""
    global _YT_DL_FAIL_COUNT, _YT_BLOCKED_THIS_RUN
    if _YT_BLOCKED_THIS_RUN:
        return False

    if os.path.exists(out_path):
        os.remove(out_path)

    client_profiles = [
        ["--extractor-args", "youtube:player_client=android_vr,ios"],
        ["--extractor-args", "youtube:player_client=tv_embedded,mweb"],
    ]

    last_err = ""
    for extra_args in client_profiles:
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "--geo-bypass",
            "--max-filesize", "20M",
            "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", out_path,
            *extra_args,
            video_url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 35_000:
                _YT_DL_FAIL_COUNT = 0
                return True
            last_err = (res.stderr or "")[-220:].replace("\n", " ")
        except Exception as e:
            last_err = str(e)[:160]
        if os.path.exists(out_path):
            os.remove(out_path)

    _YT_DL_FAIL_COUNT += 1
    if "sign in to confirm" in last_err.lower() or _YT_DL_FAIL_COUNT >= 3:
        _YT_BLOCKED_THIS_RUN = True
        print(f"[ChromaFetch] YouTube blocked runner IP ({last_err[:120]}). Switching directly to Pixabay Chroma!")
    return False


def _trim_and_cache_cat_meme(src_path: str, cache_path: str, best_start: float, src_dur: float):
    """يقص مقطع الكروما إلى 5.5 ثوانٍ نظيفة وخفيفة (<1.5MB) لحفظه دائماً في المستودع مع صوته الحقيقي."""
    if not os.path.exists(src_path):
        raise RuntimeError(f"Source chroma file missing before trim: {src_path}")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    keep_dur = min(5.8, max(2.2, src_dur - best_start))
    audio_args = ["-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2"] if has_audio_stream(src_path) else ["-an"]

    run_ffmpeg([
        "ffmpeg", "-y",
        "-ss", f"{best_start:.2f}",
        "-i", src_path,
        "-t", f"{keep_dur:.2f}",
        "-vf", "scale='min(960,iw)':-2:flags=lanczos,fps=30,format=yuv420p",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        *audio_args,
        "-movflags", "+faststart",
        cache_path,
    ], f"cache_cat_meme_{os.path.basename(cache_path)}")


def _pixabay_greenscreen_fallback(emotion: str, tmp_dl: str) -> tuple:
    """
    احتياطي Pixabay لمقاطع القطط بالكروما الخضراء مع منع حذف الملف عند النجاح
    ومنع تكرار نفس المقطع لمشاعر مختلفة قدر الإمكان.
    """
    if not config.PIXABAY_API_KEY:
        return False, None

    queries = [
        f"{emotion} cat green screen",
        "cat green screen",
        "green screen cat",
        "funny cat green screen",
        "kitten green screen",
        "cat chroma key",
    ]

    # تمريرة أولى للبحث عن مقطع جديد لم يُستخدم لشعور آخر، ثم تمريرة ثانية عند نفاد المقاطع الفريدة
    for allow_reuse in (False, True):
        for q in queries:
            cands = _search_pixabay_videos(q, allow_animals=True)
            for c in cands[:8]:
                if not allow_reuse and c["id"] in _USED_PX_CHROMA_IDS:
                    continue
                try:
                    _download_file(c["url"], tmp_dl)
                    ok, msg, meta = analyze_greenscreen_clip(tmp_dl)
                    if ok:
                        _USED_PX_CHROMA_IDS.add(c["id"])
                        print(f"[PixabayChroma] APPROVED {c['id']} for '{emotion}' ({msg})")
                        # لا نحذف tmp_dl هنا؛ سيتم حذفه بعد انتهاء _trim_and_cache_cat_meme
                        return True, meta
                    print(f"[PixabayChroma] Rejected {c['id']}: {msg}")
                    if os.path.exists(tmp_dl):
                        os.remove(tmp_dl)
                except Exception as e:
                    print(f"[PixabayChroma] Candidate {c['id']} error: {str(e)[:110]}")
                    if os.path.exists(tmp_dl):
                        os.remove(tmp_dl)
    return False, None


def get_cat_meme_asset(emotion: str, work_dir: str) -> dict:
    """
    يجلب مقطع قط ميمز كروما خضراء معتمد للشعور المطلوب:
    1. يستخدم النسخة المحفوظة مسبقاً في assets/cat_memes/{emotion}.mp4 فوراً إن وجدت.
    2. يحمّل ويفحص بالكروما + Groq Vision ويحفظها في المستودع لإعادة الاستخدام.
    3. عند حظر يوتيوب ينتقل فوراً إلى Pixabay Chroma دون إضاعة الدقائق.
    """
    os.makedirs(config.CAT_MEME_ASSETS_DIR, exist_ok=True)
    cache_path = os.path.join(config.CAT_MEME_ASSETS_DIR, f"{emotion}.mp4")

    # 1. فحص المكتبة الدائمة في المستودع
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 35_000:
        ok, msg, meta = analyze_greenscreen_clip(cache_path)
        if ok:
            meta.pop("rep_frame", None)
            print(f"[ChromaCache] Loaded verified cached meme '{emotion}' ({msg})")
            return meta
        else:
            print(f"[ChromaCache] Cached '{emotion}' failed verification ({msg}); re-fetching...")
            os.remove(cache_path)

    # 2. جلب مقطع كروما خضراء حقيقي بصوته عبر yt-dlp (إن لم يُحظر)
    spec = config.CAT_MEME_CATALOG.get(emotion, config.CAT_MEME_CATALOG["shocked"])
    tmp_raw = os.path.join(work_dir, f"dl_cat_{emotion}.mp4")

    if not _YT_BLOCKED_THIS_RUN:
        for q in spec["queries"]:
            if _YT_BLOCKED_THIS_RUN:
                break
            candidates = _ytdlp_search_candidates(q, limit=4)
            for url, title in candidates:
                if _YT_BLOCKED_THIS_RUN:
                    break
                print(f"[ChromaFetch] Testing '{emotion}' candidate: {title[:55]}")
                if not _ytdlp_download_clip(url, tmp_raw):
                    continue
                try:
                    ok, msg, meta = analyze_greenscreen_clip(tmp_raw)
                    if not ok:
                        print(f"[ChromaScan] Rejected '{title[:40]}': {msg}")
                        continue

                    rep = meta.pop("rep_frame", None)
                    if rep is not None:
                        vis_ok, vis_msg = verify_greenscreen_cat_vision(rep, emotion)
                        if not vis_ok:
                            print(f"[ChromaScan] Rejected by Vision: {vis_msg}")
                            continue

                    _trim_and_cache_cat_meme(tmp_raw, cache_path, meta["best_start"], meta["src_dur"])
                    ok2, msg2, meta2 = analyze_greenscreen_clip(cache_path)
                    if ok2:
                        meta2.pop("rep_frame", None)
                        print(f"[ChromaFetch] CACHED NEW MEME '{emotion}' ({msg2}) | audio={has_audio_stream(cache_path)}")
                        return meta2
                except Exception as e:
                    print(f"[ChromaFetch] Candidate error: {str(e)[:120]}")
                finally:
                    if os.path.exists(tmp_raw):
                        os.remove(tmp_raw)

    # 3. احتياطي Pixabay Green Screen (يعمل بأمان دون حذف مبكر للملف)
    ok_px, meta_px = _pixabay_greenscreen_fallback(emotion, tmp_raw)
    if ok_px and meta_px:
        try:
            meta_px.pop("rep_frame", None)
            _trim_and_cache_cat_meme(meta_px["path"], cache_path, meta_px["best_start"], meta_px["src_dur"])
        finally:
            if os.path.exists(tmp_raw):
                os.remove(tmp_raw)

        ok2, msg2, meta2 = analyze_greenscreen_clip(cache_path)
        if ok2:
            meta2.pop("rep_frame", None)
            print(f"[ChromaFetch] CACHED PIXABAY MEME '{emotion}' ({msg2}) | audio={has_audio_stream(cache_path)}")
            return meta2

    # 4. احتياطي الشعور البديل أو أي مقطع كروما معتمد موجود بالفعل في المكتبة
    fb_emotion = spec.get("fallback")
    if fb_emotion and fb_emotion != emotion:
        fb_path = os.path.join(config.CAT_MEME_ASSETS_DIR, f"{fb_emotion}.mp4")
        if os.path.exists(fb_path):
            ok_fb, _, meta_fb = analyze_greenscreen_clip(fb_path)
            if ok_fb:
                meta_fb.pop("rep_frame", None)
                print(f"[ChromaFetch] Using verified fallback emotion '{fb_emotion}' for '{emotion}'")
                return meta_fb

    existing_memes = glob.glob(os.path.join(config.CAT_MEME_ASSETS_DIR, "*.mp4"))
    for ex_path in existing_memes:
        ok_ex, _, meta_ex = analyze_greenscreen_clip(ex_path)
        if ok_ex:
            meta_ex.pop("rep_frame", None)
            print(f"[ChromaFetch] Reusing verified local meme '{os.path.basename(ex_path)}' for '{emotion}'")
            return meta_ex

    raise RuntimeError(
        f"Failed to acquire any verified green-screen cat meme for '{emotion}'."
    )


# ==============================================================================
# 4. محرك جلب خلفيات الأماكن الحقيقية النظيفة (Pixabay / Pexels — صفر حيوانات دخيلة)
# ==============================================================================
def _search_pixabay_videos(query: str, allow_animals: bool = False) -> list:
    if not config.PIXABAY_API_KEY:
        return []
    key = (query.lower().strip(), allow_animals)
    if key in _PIXABAY_VID_CACHE:
        return _PIXABAY_VID_CACHE[key]

    results = []
    try:
        resp = requests.get(
            PIXABAY_VIDEO_URL,
            params={
                "key": config.PIXABAY_API_KEY,
                "q": query,
                "video_type": "film",
                "safesearch": "true",
                "per_page": 20,
                "order": "popular",
            },
            timeout=25,
        )
        if resp.status_code == 200:
            for h in resp.json().get("hits") or []:
                tags = str(h.get("tags") or "").lower()
                if not allow_animals and any(bad in tags for bad in ANIMAL_TAG_BLOCKLIST):
                    continue
                vids = h.get("videos") or {}
                for tier in ("medium", "large", "small"):
                    info = vids.get(tier) or {}
                    url = info.get("url")
                    w, ht = int(info.get("width") or 0), int(info.get("height") or 0)
                    sz = int(info.get("size") or 0)
                    if url and w >= config.MIN_CLIP_WIDTH and ht >= config.MIN_CLIP_HEIGHT:
                        if tier == "large" and sz > 25_000_000 and vids.get("medium", {}).get("url"):
                            continue
                        results.append({
                            "id": f"pxv_{h.get('id')}",
                            "kind": "video",
                            "url": url,
                            "width": w,
                            "height": ht,
                            "duration": float(h.get("duration") or 6.0),
                            "tags": tags,
                        })
                        break
    except Exception as e:
        print(f"[Background] Pixabay video search error: {str(e)[:120]}")

    _PIXABAY_VID_CACHE[key] = results
    return results


def _search_pixabay_photos(query: str) -> list:
    if not config.PIXABAY_API_KEY:
        return []
    key = query.lower().strip()
    if key in _PIXABAY_IMG_CACHE:
        return _PIXABAY_IMG_CACHE[key]

    results = []
    try:
        resp = requests.get(
            PIXABAY_IMAGE_URL,
            params={
                "key": config.PIXABAY_API_KEY,
                "q": query,
                "image_type": "photo",
                "safesearch": "true",
                "per_page": 18,
                "order": "popular",
            },
            timeout=20,
        )
        if resp.status_code == 200:
            for h in resp.json().get("hits") or []:
                tags = str(h.get("tags") or "").lower()
                if any(bad in tags for bad in ANIMAL_TAG_BLOCKLIST):
                    continue
                url = h.get("largeImageURL") or h.get("webformatURL")
                if url:
                    results.append({
                        "id": f"pxi_{h.get('id')}",
                        "kind": "image",
                        "url": url,
                        "tags": tags,
                    })
    except Exception as e:
        print(f"[Background] Pixabay photo search error: {str(e)[:120]}")

    _PIXABAY_IMG_CACHE[key] = results
    return results


def _search_pexels_videos(query: str) -> list:
    if not config.PEXELS_API_KEY:
        return []
    key = query.lower().strip()
    if key in _PEXELS_VID_CACHE:
        return _PEXELS_VID_CACHE[key]

    results = []
    try:
        resp = requests.get(
            PEXELS_VIDEO_URL,
            headers={"Authorization": config.PEXELS_API_KEY},
            params={"query": query, "orientation": "portrait", "per_page": 12},
            timeout=20,
        )
        if resp.status_code == 200:
            for v in resp.json().get("videos") or []:
                files = [
                    f for f in (v.get("video_files") or [])
                    if f.get("link") and int(f.get("width") or 0) >= config.MIN_CLIP_WIDTH
                ]
                if not files:
                    continue
                files.sort(key=lambda f: abs(int(f.get("height") or 0) - 1280))
                pick = files[0]
                results.append({
                    "id": f"pxlv_{v.get('id')}",
                    "kind": "video",
                    "url": pick["link"],
                    "width": int(pick.get("width") or 720),
                    "height": int(pick.get("height") or 1280),
                    "duration": float(v.get("duration") or 6.0),
                    "tags": query.lower(),
                })
    except Exception as e:
        print(f"[Background] Pexels search error: {str(e)[:120]}")

    _PEXELS_VID_CACHE[key] = results
    return results


def fetch_clean_scene_background(bg_queries: list, theme: str, total_dur: float, out_bg_mp4: str, work_dir: str) -> str:
    """
    يجلب خلفية مكان حقيقي (مطبخ، مكتب، غرفة، فصل) خالية من الحيوانات ويجهزها بضبابية خفيفة
    لتبرز شخصيات القطط والنصوص فوقها باحترافية عالية.
    """
    tmp_bg = os.path.join(work_dir, "raw_bg_cand")
    queries = list(bg_queries or []) + ["modern apartment interior", "office room interior"]

    for q in queries:
        cands = _search_pexels_videos(q) + _search_pixabay_videos(q, allow_animals=False)
        random.shuffle(cands)
        for c in cands[:4]:
            dl_path = tmp_bg + ".mp4"
            try:
                _download_file(c["url"], dl_path)
                cap = cv2.VideoCapture(dl_path)
                ok, frame = cap.read()
                cap.release()
                if not ok or frame is None:
                    continue
                vis_ok, vis_msg = verify_background_vision(frame, theme)
                if not vis_ok:
                    print(f"[Background] Skipped {c['id']}: {vis_msg}")
                    continue

                vf = (
                    f"fps={config.FPS},"
                    f"scale={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT},"
                    "gblur=sigma=2.2,eq=brightness=-0.06:contrast=1.05:saturation=1.04,format=yuv420p,setsar=1"
                )
                run_ffmpeg([
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", dl_path,
                    "-t", f"{total_dur + 2.0:.2f}",
                    "-vf", vf,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-r", str(config.FPS),
                    "-an", out_bg_mp4,
                ], "prepare_bg_video")
                print(f"[Background] APPROVED real video scene ({c['id']} | q='{q}' | {vis_msg})")
                return out_bg_mp4
            except Exception as e:
                print(f"[Background] Candidate {c['id']} error: {str(e)[:110]}")
            finally:
                if os.path.exists(dl_path):
                    os.remove(dl_path)

    for q in queries:
        photos = _search_pixabay_photos(q)
        random.shuffle(photos)
        for p in photos[:4]:
            dl_img = tmp_bg + ".jpg"
            try:
                _download_file(p["url"], dl_img)
                frame = cv2.imread(dl_img)
                if frame is None:
                    continue
                vis_ok, vis_msg = verify_background_vision(frame, theme)
                if not vis_ok:
                    continue

                vf = (
                    f"scale=1160:2062:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop=1160:2062,"
                    f"crop={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}:x='40+28*sin(0.35*t)':y='71+24*cos(0.28*t)',"
                    "gblur=sigma=2.4,eq=brightness=-0.06:contrast=1.05,format=yuv420p,setsar=1"
                )
                run_ffmpeg([
                    "ffmpeg", "-y", "-loop", "1", "-r", str(config.FPS), "-i", dl_img,
                    "-t", f"{total_dur + 2.0:.2f}",
                    "-vf", vf,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-r", str(config.FPS),
                    "-an", out_bg_mp4,
                ], "prepare_bg_photo")
                print(f"[Background] APPROVED real room photo ({p['id']} | q='{q}')")
                return out_bg_mp4
            except Exception as e:
                print(f"[Background] Photo candidate error: {str(e)[:110]}")
            finally:
                if os.path.exists(dl_img):
                    os.remove(dl_img)

    raise RuntimeError("Failed to fetch a clean background scene from Pixabay/Pexels.")


# ==============================================================================
# 5. توليد طبقة التصميم والنصوص بـ Pillow (POV Banner + بطاقات الأدوار + الحوار)
# ==============================================================================
def _load_bold_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _wrap_lines_to_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list:
    words = text.split()
    lines = []
    cur = []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines or [text]


def render_beat_ui_overlay(
    out_png: str,
    pov_banner: str,
    line_text: str,
    speaker: str,
    char_a_label: str,
    char_b_label: str,
    has_b: bool,
    cat_a_top_anchor: tuple,
    cat_b_top_anchor: tuple = None,
):
    """
    يرسم طبقة واجهة احترافية شفافة (1080x1920 RGBA) مضمونة المقاسات دون أي قص للنصوص:
    - بطاقة POV بيضاء علوية نظيفة (نمط Shorts الفيروسي).
    - شارات الأدوار فوق كل قط (ME / BOSS / MOM) مع تمييز المتحدث النشط.
    - سطر الحوار الكوميدي العريض أسفل الشخصيات داخل المنطقة الآمنة ليوتيوب.
    """
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pov_font = _load_bold_font(48)
    pov_lines = _wrap_lines_to_width(draw, pov_banner, pov_font, max_w=860)[:3]
    line_h = 62
    box_h = len(pov_lines) * line_h + 44
    box_w = 940
    bx0 = (W - box_w) // 2
    by0 = 148
    bx1 = bx0 + box_w
    by1 = by0 + box_h

    draw.rounded_rectangle([bx0 + 6, by0 + 8, bx1 + 6, by1 + 8], radius=28, fill=(0, 0, 0, 115))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=28, fill=(255, 255, 255, 245))

    ty = by0 + 22
    for ln in pov_lines:
        bb = draw.textbbox((0, 0), ln, font=pov_font)
        tw = bb[2] - bb[0]
        draw.text(((W - tw) // 2, ty), ln, font=pov_font, fill=(18, 18, 22, 255))
        ty += line_h

    def draw_role_pill(cx: int, top_y: int, label: str, active: bool, is_a: bool):
        pill_font = _load_bold_font(36)
        bb = draw.textbbox((0, 0), label, font=pill_font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        pw = max(130, tw + 52)
        ph = th + 28
        px0 = max(30, min(W - pw - 30, cx - pw // 2))
        py0 = max(by1 + 26, min(1100, top_y - ph - 18))
        if active:
            bg_col = (0, 194, 255, 245) if is_a else (255, 92, 66, 245)
            txt_col = (12, 14, 18, 255) if is_a else (255, 255, 255, 255)
            outline_col = (255, 255, 255, 255)
        else:
            bg_col = (35, 38, 46, 195)
            txt_col = (210, 214, 222, 230)
            outline_col = (120, 126, 138, 180)
        draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=24, fill=bg_col, outline=outline_col, width=4)
        draw.text((px0 + (pw - tw) // 2, py0 + (ph - th) // 2 - 4), label, font=pill_font, fill=txt_col)

    draw_role_pill(cat_a_top_anchor[0], cat_a_top_anchor[1], char_a_label, active=(speaker in ("A", "BOTH")), is_a=True)
    if has_b and cat_b_top_anchor:
        draw_role_pill(cat_b_top_anchor[0], cat_b_top_anchor[1], char_b_label, active=(speaker in ("B", "BOTH")), is_a=False)

    cap_font = _load_bold_font(62)
    cap_lines = _wrap_lines_to_width(draw, line_text, cap_font, max_w=920)[:3]
    cap_line_h = 76
    cap_box_h = len(cap_lines) * cap_line_h + 44
    cy0 = 1368
    draw.rounded_rectangle([54, cy0, W - 54, cy0 + cap_box_h], radius=26, fill=(10, 12, 18, 195))

    accent_col = (0, 210, 255, 255) if speaker == "A" else ((255, 102, 74, 255) if speaker == "B" else (255, 224, 51, 255))
    draw.rounded_rectangle([54, cy0, 72, cy0 + cap_box_h], radius=8, fill=accent_col)

    cur_y = cy0 + 22
    text_fill = (255, 238, 88, 255) if speaker == "BOTH" else (255, 255, 255, 255)
    for ln in cap_lines:
        bb = draw.textbbox((0, 0), ln, font=cap_font)
        tw = bb[2] - bb[0]
        tx = (W - tw) // 2
        draw.text(
            (tx, cur_y),
            ln,
            font=cap_font,
            fill=text_fill,
            stroke_width=6,
            stroke_fill=(0, 0, 0, 255),
        )
        cur_y += cap_line_h

    img.save(out_png, format="PNG")


# ==============================================================================
# 6. مؤثرات ميمز واقعية وخفيفة (Vine Boom / Pop / Record Scratch) بلا موسيقى مزعجة
# ==============================================================================
def generate_meme_sfx_array(sfx_type: str, sr: int = 44100) -> np.ndarray:
    kind = str(sfx_type or "none").lower()
    if kind == "none":
        return np.zeros(1, dtype=np.float32)

    if kind == "vine_boom":
        dur = 0.55
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        freq = 36.0 + 98.0 * np.exp(-13.0 * t)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        env = np.minimum(1.0, t / 0.008) * np.exp(-5.8 * t)
        sig = np.tanh(2.1 * np.sin(phase)) * env
        return (0.72 * sig).astype(np.float32)

    if kind == "record_scratch":
        dur = 0.28
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        rng = np.random.default_rng(7)
        chirp_f = 950.0 * np.exp(-7.0 * t) + 180.0 * np.sin(2.0 * math.pi * 16.0 * t)
        phase = 2.0 * math.pi * np.cumsum(np.maximum(80.0, chirp_f)) / sr
        grit = 0.16 * rng.standard_normal(n)
        env = np.sin(math.pi * (t / dur)) ** 0.7
        return (0.45 * (np.sin(phase) + grit) * env).astype(np.float32)

    dur = 0.075
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    freq = 220.0 + 480.0 * (t / dur) ** 1.3
    phase = 2.0 * math.pi * np.cumsum(freq) / sr
    env = np.sin(math.pi * (t / dur)) ** 0.8 * np.exp(-11.0 * t)
    return (0.50 * np.sin(phase) * env).astype(np.float32)


def extract_cat_beat_audio(clip_path: str, duration: float, out_wav: str, sr: int = 44100) -> np.ndarray:
    """يستخرج الصوت الحقيقي لميم القط بدقة عالية (أو يولّد مساراً نظيفاً عند غياب الصوت)."""
    n_samples = max(1, int(round(duration * sr)))
    if not has_audio_stream(clip_path):
        return np.zeros((n_samples, 2), dtype=np.float32)

    run_ffmpeg([
        "ffmpeg", "-y",
        "-stream_loop", "-1", "-i", clip_path,
        "-t", f"{duration:.3f}",
        "-vn", "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], "extract_cat_meme_audio")

    with wave.open(out_wav, "rb") as wf:
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    data = raw.reshape(-1, 2)
    if len(data) < n_samples:
        data = np.vstack([data, np.zeros((n_samples - len(data), 2), dtype=np.float32)])
    else:
        data = data[:n_samples]

    fade = min(int(0.035 * sr), n_samples // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        data[:fade] *= ramp
        data[-fade:] *= ramp[::-1]

    rms = float(np.sqrt(np.mean(data ** 2)))
    if rms > 0.003:
        gain = min(3.2, 0.14 / rms)
        data = np.clip(data * gain, -0.92, 0.92)
    return data
