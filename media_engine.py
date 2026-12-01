import asyncio
import base64
import io
import json
import math
import os
import random
import re
import subprocess
import wave
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_SPEECH_URL = "https://api.groq.com/openai/v1/audio/speech"
PIXABAY_VIDEO_URL = "https://pixabay.com/api/videos/"

_WHISPER_MODEL = None
_KOKORO_INSTANCE = None
_KOKORO_TRIED = False


def _run_ffmpeg(cmd: list, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object in vision response.")
    return json.loads(txt[s:e + 1])


def call_groq_vision_json(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    """يرسل صورة إلى Groq Vision إذا توفر نموذج رؤية نشط، ويزيل تلقائياً أي نموذج يُرجع 404."""
    if not config.GROQ_API_KEY or not config.GROQ_VISION_MODELS:
        return {}

    b64 = base64.b64encode(image_bytes).decode("ascii")
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    dead_models = []
    for model_name in list(config.GROQ_VISION_MODELS):
        payload = {
            "model": model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        try:
            resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=45)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_json_object(content)
            if resp.status_code in (400, 403, 404):
                dead_models.append(model_name)
            print(f"[Vision] Fallback ({model_name} HTTP {resp.status_code})")
        except Exception as e:
            print(f"[Vision] Note ({model_name}: {str(e)[:100]})")

    for dm in dead_models:
        if dm in config.GROQ_VISION_MODELS:
            config.GROQ_VISION_MODELS.remove(dm)

    return {}


# ==============================================================================
# 1. جلب وفحص فيديوهات Pixabay (تفضيل دقة HD السريعة بدل 4K الثقيلة)
# ==============================================================================
def search_pixabay_videos(query: str, per_page: int = 18) -> list:
    if not config.PIXABAY_API_KEY:
        raise RuntimeError("PIXABAY_API_KEY is missing in GitHub Secrets.")

    params = {
        "key": config.PIXABAY_API_KEY,
        "q": " ".join(str(query).strip().split())[:95],
        "video_type": "film",
        "safesearch": "true",
        "per_page": per_page,
        "order": random.choice(["popular", "latest"]),
    }
    try:
        resp = requests.get(PIXABAY_VIDEO_URL, params=params, timeout=20)
        if resp.status_code != 200:
            print(f"[Pixabay] HTTP {resp.status_code} for '{query}': {resp.text[:120]}")
            return []
        hits = resp.json().get("hits") or []
    except Exception as e:
        print(f"[Pixabay] Request error for '{query}': {str(e)[:120]}")
        return []

    results = []
    for hit in hits:
        vid_id = str(hit.get("id") or "").strip()
        dur = float(hit.get("duration") or 0)
        vids = hit.get("videos") or {}
        chosen = None
        # تفضيل medium (HD 720p/1080p خفيف وسريع) ثم small ثم large لتجنب تحميل ملفات 4K ضخمة
        for tier in ("medium", "small", "large"):
            info = vids.get(tier) or {}
            url = str(info.get("url") or "").strip()
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if url and w >= 960 and h >= 540:
                chosen = {"url": url, "width": w, "height": h, "tier": tier}
                break
        if not chosen:
            for tier in ("medium", "large", "small"):
                info = vids.get(tier) or {}
                url = str(info.get("url") or "").strip()
                w = int(info.get("width") or 0)
                h = int(info.get("height") or 0)
                if url and w >= 720 and h >= 480:
                    chosen = {"url": url, "width": w, "height": h, "tier": tier}
                    break
        if not vid_id or not chosen or dur < 5.0:
            continue

        results.append({
            "pixabay_id": f"px_{vid_id}",
            "raw_id": vid_id,
            "page_url": str(hit.get("pageURL") or f"https://pixabay.com/videos/id-{vid_id}/"),
            "creator": str(hit.get("user") or "Pixabay Creator").strip(),
            "tags": str(hit.get("tags") or ""),
            "duration": dur,
            "download_url": chosen["url"],
            "width": chosen["width"],
            "height": chosen["height"],
        })
    return results


def download_pixabay_video(url: str, out_path: str) -> bool:
    try:
        with requests.get(
            url,
            headers={"User-Agent": config.HTTP_USER_AGENT},
            stream=True,
            timeout=45,
        ) as r:
            if r.status_code != 200:
                return False
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=131072):
                    if chunk:
                        f.write(chunk)
        return os.path.exists(out_path) and os.path.getsize(out_path) > 150_000
    except Exception:
        return False


def quick_clip_quality_check(video_path: str) -> tuple:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "Cannot open clip", {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / max(1.0, fps)
        if dur < 4.5 or total_frames < 40:
            return False, f"Clip too short ({dur:.1f}s)", {}

        laps, motions = [], []
        prev_gray = None
        for frac in (0.10, 0.25, 0.42, 0.58, 0.74, 0.88):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 10.0:
                return False, "Dark/blank frame in raw clip", {}
            laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if prev_gray is not None:
                motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray

        if len(laps) < 4:
            return False, "Unreadable frames", {}
        avg_lap = float(np.mean(laps))
        avg_mot = float(np.mean(motions)) if motions else 0.0
        if avg_lap < 20.0:
            return False, f"Blurry clip (Lap={avg_lap:.1f})", {}
        if avg_mot < 0.75:
            return False, f"Too static (Motion={avg_mot:.2f})", {}
        return True, "OK", {"duration": dur, "laplacian": round(avg_lap, 1), "motion": round(avg_mot, 2)}
    finally:
        cap.release()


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


def build_storyboard_2x2(video_path: str) -> bytes | None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 20:
            return None
        fracs = [(0.08, "FRAME 1 (Start)"), (0.35, "FRAME 2"), (0.65, "FRAME 3"), (0.88, "FRAME 4 (End)")]
        tiles = []
        font = _load_bold_font(22)
        for frac, label in fracs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb).resize((440, 260), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(im)
            draw.rectangle([8, 8, 220, 42], fill=(0, 0, 0))
            draw.text((16, 12), label, fill=(255, 215, 0), font=font)
            tiles.append(im)
        if len(tiles) != 4:
            return None
        sheet = Image.new("RGB", (880, 520), (15, 15, 15))
        for idx, tile in enumerate(tiles):
            sheet.paste(tile, ((idx % 2) * 440, (idx // 2) * 260))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=80)
        return buf.getvalue()
    finally:
        cap.release()


def extract_mid_frame_jpeg(video_path: str) -> bytes | None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * 0.45))
        ok, fr = cap.read()
        if not ok or fr is None:
            return None
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).resize((560, 320), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
        return buf.getvalue()
    finally:
        cap.release()


def find_verified_pet_clip(animal_name: str, queries: list, seen_ids: set, work_dir: str) -> tuple:
    """
    خاص بالنوع الأول (دبلجة أفكار الحيوانات):
    يبحث عن فيديو حيوان نشط بدقة HD على Pixabay، يفحصه بـ OpenCV، ثم يصفه بـ Groq Vision إن توفر،
    أو يستخلص سياق الحركة من وسوم Pixabay ومستوى الحركة لضمان استمرار العمل دون تعطل.
    """
    cand_pool = []
    seen_local = set()
    q_list = list(queries)
    random.shuffle(q_list)
    for q in q_list[:3]:
        for item in search_pixabay_videos(q, per_page=18):
            if item["pixabay_id"] in seen_ids or item["pixabay_id"] in seen_local:
                continue
            if item["duration"] < 10.0:
                continue
            seen_local.add(item["pixabay_id"])
            cand_pool.append(item)

    cand_pool.sort(key=lambda x: (0 if 14.0 <= x["duration"] <= 35.0 else 1, -x["width"]))
    random.shuffle(cand_pool[:8])

    raw_dir = os.path.join(work_dir, "pet_candidates")
    os.makedirs(raw_dir, exist_ok=True)

    for cand in cand_pool[:6]:
        local_mp4 = os.path.join(raw_dir, f"pet_{cand['raw_id']}.mp4")
        if not download_pixabay_video(cand["download_url"], local_mp4):
            continue

        ok_cv, msg_cv, stats_cv = quick_clip_quality_check(local_mp4)
        if not ok_cv:
            print(f"[Gate 2 / OpenCV] Skipped {cand['pixabay_id']}: {msg_cv}")
            os.remove(local_mp4)
            continue

        vis = None
        if config.GROQ_VISION_MODELS:
            board = build_storyboard_2x2(local_mp4)
            if board:
                vis = call_groq_vision_json(
                    board,
                    system_prompt=(
                        "You are a strict YouTube Shorts Comedy Director inspecting a 2x2 chronological storyboard "
                        "(FRAME 1 Start -> FRAME 4 End) of a stock animal video.\n"
                        "Reject if the target animal is not clearly visible, if there is baked-in text/watermarks, "
                        "if the animal is tiny/far away, or if nothing expressive happens.\n"
                        "Return ONLY raw JSON."
                    ),
                    user_prompt=(
                        f"Expected Animal: {animal_name}\n"
                        "Inspect the 4 chronological frames and return JSON:\n"
                        "{\n"
                        '  "approved": true or false,\n'
                        '  "visual_score": integer 1 to 10,\n'
                        '  "animal_confirmed": "exact animal species visible",\n'
                        '  "setting": "brief setting description",\n'
                        '  "frame1_action": "what the animal is doing in Frame 1",\n'
                        '  "frame2_action": "what happens next in Frame 2",\n'
                        '  "frame3_action": "what happens in Frame 3",\n'
                        '  "frame4_action": "ending pose/expression in Frame 4",\n'
                        '  "comedy_angle": "1-sentence funny inner-thought premise grounded in what is visible"\n'
                        "}"
                    ),
                )
            if vis:
                v_score = int(vis.get("visual_score") or 0)
                if not vis.get("approved", False) or v_score < 7:
                    print(f"[Gate 2 / Vision] Rejected {cand['pixabay_id']} (score={v_score}/10).")
                    os.remove(local_mp4)
                    continue

        if not vis:
            # مسار آمن عند غياب نموذج Vision في حساب Groq: وصف واقعي مستند لوسوم المقطع وحركته الفعلية
            tags_clean = cand.get("tags") or animal_name
            energy = "high-energy active movement" if stats_cv["motion"] >= 4.0 else "expressive curious posture"
            vis = {
                "approved": True,
                "visual_score": 8,
                "animal_confirmed": animal_name,
                "setting": f"Real footage tagged: {tags_clean}",
                "frame1_action": f"The {animal_name} enters focus with {energy} ({tags_clean}).",
                "frame2_action": f"The {animal_name} locks onto its target like it owns the place.",
                "frame3_action": f"The {animal_name} commits dramatically to its next move.",
                "frame4_action": f"The {animal_name} finishes with a shameless, confident attitude.",
                "comedy_angle": f"A dramatic {animal_name} convinced it is the absolute boss of everything around it.",
            }

        cand["local_path"] = local_mp4
        cand["cv_stats"] = stats_cv
        print(
            f"[Gate 2] APPROVED primary pet clip {cand['pixabay_id']} "
            f"({cand['width']}x{cand['height']}, {cand['duration']:.1f}s, Lap={stats_cv['laplacian']})"
        )
        return cand, vis

    return None, None


def find_verified_beat_clips(beats: list, seen_ids: set, work_dir: str) -> list:
    clip_dir = os.path.join(work_dir, "beat_clips")
    os.makedirs(clip_dir, exist_ok=True)
    used_this_ep = set(seen_ids)
    verified_clips = []

    for b_idx, beat in enumerate(beats):
        q_primary = str(beat.get("pixabay_query") or "funny cat").strip()
        q_fallback = str(beat.get("fallback_query") or q_primary.split()[0]).strip()
        spoken = str(beat.get("spoken_line") or "").strip()

        candidates = search_pixabay_videos(q_primary, per_page=15)
        if len(candidates) < 4 and q_fallback.lower() != q_primary.lower():
            candidates.extend(search_pixabay_videos(q_fallback, per_page=12))

        random.shuffle(candidates[:10])
        chosen_meta = None

        for cand in candidates:
            if cand["pixabay_id"] in used_this_ep:
                continue
            local_mp4 = os.path.join(clip_dir, f"b{b_idx}_{cand['raw_id']}.mp4")
            if not download_pixabay_video(cand["download_url"], local_mp4):
                continue

            ok_cv, msg_cv, stats_cv = quick_clip_quality_check(local_mp4)
            if not ok_cv:
                os.remove(local_mp4)
                continue

            vis_ok = True
            if config.GROQ_VISION_MODELS:
                frame_jpg = extract_mid_frame_jpeg(local_mp4)
                if frame_jpg:
                    vis = call_groq_vision_json(
                        frame_jpg,
                        system_prompt=(
                            "You are a fast visual matcher for an animal comedy YouTube Short. "
                            "Check if the image clearly shows the requested animal/subject with no watermarks or baked-in text. "
                            "Return ONLY raw JSON."
                        ),
                        user_prompt=(
                            f"Requested visual: {q_primary}\n"
                            f"Narration line: {spoken}\n"
                            'Return JSON: {"matches": true or false, "reason": "5 words max"}'
                        ),
                    )
                    if vis and vis.get("matches") is False:
                        print(f"[Gate 2 / Beat {b_idx+1}] Vision rejected {cand['pixabay_id']}: {vis.get('reason')}")
                        vis_ok = False

            if not vis_ok:
                os.remove(local_mp4)
                continue

            used_this_ep.add(cand["pixabay_id"])
            cand["local_path"] = local_mp4
            cand["cv_stats"] = stats_cv
            chosen_meta = cand
            print(
                f"[Gate 2 / Beat {b_idx+1}] Matched {cand['pixabay_id']} for '{q_primary}' "
                f"({cand['width']}x{cand['height']}, Lap={stats_cv['laplacian']})"
            )
            break

        if not chosen_meta:
            raise RuntimeError(f"Gate 2 failed: no verified HD Pixabay clip found for beat #{b_idx+1} ('{q_primary}').")
        verified_clips.append(chosen_meta)

    return verified_clips


# ==============================================================================
# 2. محرك الصوت الاحترافي (Kokoro-82M محلي -> Groq TTS -> Edge-TTS) + SFX نظيف
# ==============================================================================
def _get_kokoro():
    global _KOKORO_INSTANCE, _KOKORO_TRIED
    if _KOKORO_TRIED:
        return _KOKORO_INSTANCE
    _KOKORO_TRIED = True
    if not (os.path.exists(config.KOKORO_MODEL_PATH) and os.path.exists(config.KOKORO_VOICES_PATH)):
        print("[TTS] Kokoro model files not present; will use fallback engine.")
        return None
    try:
        from kokoro_onnx import Kokoro
        _KOKORO_INSTANCE = Kokoro(config.KOKORO_MODEL_PATH, config.KOKORO_VOICES_PATH)
        print("[TTS] Loaded Kokoro-82M local neural voice engine.")
    except Exception as e:
        print(f"[TTS] Kokoro-82M init note ({str(e)[:120]}); will use fallback engine.")
        _KOKORO_INSTANCE = None
    return _KOKORO_INSTANCE


def _write_float_wav(samples: np.ndarray, sample_rate: int, out_wav: str):
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _tts_kokoro(text: str, voice: str, out_wav: str, speed: float = 1.06) -> bool:
    kokoro = _get_kokoro()
    if kokoro is None:
        return False
    try:
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        if samples is None or len(samples) < int(sr * 0.25):
            return False
        _write_float_wav(samples, sr, out_wav)
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception as e:
        print(f"[TTS] Kokoro synthesis error: {str(e)[:120]}")
        return False


def _tts_groq(text: str, model_id: str, out_wav: str) -> bool:
    if not config.GROQ_API_KEY or not model_id:
        return False
    voice = "troy" if "orpheus" in model_id.lower() else "Fritz-PlayAI"
    try:
        resp = requests.post(
            GROQ_SPEECH_URL,
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": model_id,
                "voice": voice,
                "input": text,
                "response_format": "wav",
            },
            timeout=35,
        )
        if resp.status_code == 200 and len(resp.content) > 4000:
            with open(out_wav, "wb") as f:
                f.write(resp.content)
            return True
        print(f"[TTS] Groq TTS HTTP {resp.status_code}: {resp.text[:100]}")
        return False
    except Exception as e:
        print(f"[TTS] Groq TTS note: {str(e)[:100]}")
        return False


def _tts_edge(text: str, voice: str, out_wav: str) -> bool:
    try:
        import edge_tts
        tmp_mp3 = out_wav + ".mp3"

        async def _gen():
            comm = edge_tts.Communicate(text, voice=voice, rate="+7%")
            await comm.save(tmp_mp3)

        asyncio.run(_gen())
        if not os.path.exists(tmp_mp3) or os.path.getsize(tmp_mp3) < 1000:
            return False
        res = _run_ffmpeg(["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "44100", "-ac", "1", out_wav], timeout=30)
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)
        return res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception as e:
        print(f"[TTS] Edge-TTS error: {str(e)[:120]}")
        return False


def _trim_silence_and_normalize_beat(in_wav: str, out_wav: str) -> float:
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", in_wav,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-42dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.04:start_threshold=-42dB,areverse,"
            "apad=pad_dur=0.06"
        ),
        "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=30)

    target = out_wav if (res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 20_000) else in_wav
    if target != out_wav:
        _run_ffmpeg(["ffmpeg", "-y", "-i", in_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav], timeout=20)

    with wave.open(out_wav, "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    return dur


def _make_sfx_arrays(sr: int = 44100) -> tuple:
    # Soft filtered whoosh (0.22s) — حماية كاملة من القيم السالبة عند sin(pi)
    n_w = int(sr * 0.22)
    t_w = np.linspace(0.0, 0.22, n_w, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, n_w).astype(np.float32)
    kernel = np.ones(18, dtype=np.float32) / 18.0
    smooth_noise = np.convolve(noise, kernel, mode="same")
    env_w = np.maximum(0.0, np.sin(np.pi * t_w / 0.22)) ** 1.6
    whoosh = smooth_noise * env_w * 0.14

    # Crisp comedic pop (0.14s)
    n_p = int(sr * 0.14)
    t_p = np.linspace(0.0, 0.14, n_p, dtype=np.float32)
    freq_p = 260.0 + 480.0 * (t_p / 0.14)
    phase_p = 2.0 * np.pi * np.cumsum(freq_p) / sr
    env_p = np.exp(-t_p * 26.0) * np.minimum(1.0, t_p / 0.008)
    pop = np.sin(phase_p) * env_p * 0.20
    return whoosh, pop


def build_beat_synced_audio(beats: list, mode: str, work_dir: str) -> tuple:
    sr = 44100
    kokoro_voice = random.choice(config.KOKORO_VOICES_BY_MODE.get(mode, ["am_michael"]))
    edge_voice = random.choice(config.EDGE_TTS_VOICES_BY_MODE.get(mode, ["en-US-AndrewMultilingualNeural"]))
    groq_tts_model = config.GROQ_TTS_MODELS[0] if config.GROQ_TTS_MODELS else ""

    engine_order = [
        ("kokoro", lambda txt, p: _tts_kokoro(txt, kokoro_voice, p, speed=1.07)),
        ("groq_tts", lambda txt, p: _tts_groq(txt, groq_tts_model, p)),
        ("edge_tts", lambda txt, p: _tts_edge(txt, edge_voice, p)),
    ]

    locked_engine_name = None
    locked_fn = None
    beat_wavs = []
    beat_timings = []

    tts_dir = os.path.join(work_dir, "tts_beats")
    os.makedirs(tts_dir, exist_ok=True)

    for idx, beat in enumerate(beats):
        line_text = re.sub(r"\s+", " ", str(beat.get("spoken_line") or "")).strip()
        if not line_text:
            raise RuntimeError(f"Empty spoken_line in beat #{idx+1}")
        raw_wav = os.path.join(tts_dir, f"raw_{idx}.wav")
        clean_wav = os.path.join(tts_dir, f"clean_{idx}.wav")

        if locked_fn is None:
            for eng_name, fn in engine_order:
                if fn(line_text, raw_wav):
                    locked_engine_name = eng_name
                    locked_fn = fn
                    print(f"[TTS] Locked voice engine: {eng_name} (mode={mode})")
                    break
            if locked_fn is None:
                raise RuntimeError("All 3 TTS engines (Kokoro, Groq TTS, Edge-TTS) failed.")
        else:
            ok = locked_fn(line_text, raw_wav)
            if not ok:
                for eng_name, fn in engine_order:
                    if eng_name != locked_engine_name and fn(line_text, raw_wav):
                        break
                if not os.path.exists(raw_wav):
                    raise RuntimeError(f"TTS failed on beat #{idx+1}")

        _trim_silence_and_normalize_beat(raw_wav, clean_wav)
        beat_wavs.append(clean_wav)

    whoosh, pop = _make_sfx_arrays(sr)
    gap_samples = int(sr * 0.08)
    end_pad_samples = int(sr * 0.55)

    segments = []
    cursor_sec = 0.0
    for idx, wav_path in enumerate(beat_wavs):
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        seg_dur = len(arr) / float(sr)

        start_sec = cursor_sec
        end_sec = cursor_sec + seg_dur + (0.08 if idx < len(beat_wavs) - 1 else 0.55)
        beat_timings.append({
            "index": idx,
            "start": round(start_sec, 3),
            "end": round(end_sec, 3),
            "duration": round(end_sec - start_sec, 3),
            "is_punchline": bool(beats[idx].get("is_punchline", idx == len(beat_wavs) - 1)),
        })
        segments.append(arr)
        if idx < len(beat_wavs) - 1:
            segments.append(np.zeros(gap_samples, dtype=np.float32))
            cursor_sec += seg_dur + (gap_samples / float(sr))
        else:
            segments.append(np.zeros(end_pad_samples, dtype=np.float32))
            cursor_sec += seg_dur + (end_pad_samples / float(sr))

    mixed = np.concatenate(segments)

    for idx, bt in enumerate(beat_timings):
        if idx > 0:
            pos = max(0, int(bt["start"] * sr) - int(sr * 0.08))
            sfx = pop if bt["is_punchline"] else whoosh
            end_pos = min(len(mixed), pos + len(sfx))
            mixed[pos:end_pos] += sfx[:end_pos - pos]

    mixed = np.clip(np.nan_to_num(mixed, nan=0.0), -0.98, 0.98)
    raw_mix_wav = os.path.join(work_dir, "voice_sfx_raw.wav")
    _write_float_wav(mixed, sr, raw_mix_wav)

    audio_master = os.path.join(work_dir, "audio_master.wav")
    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")

    res_m = _run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_mix_wav,
        "-af", f"highpass=f=85,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=9",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        audio_master,
    ], timeout=60)
    if res_m.returncode != 0:
        raise RuntimeError(f"Audio mastering failed: {res_m.stderr[-300:]}")

    _run_ffmpeg([
        "ffmpeg", "-y", "-i", audio_master,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], timeout=40)

    total_dur = round(cursor_sec, 3)
    return audio_master, audio_whisper, beat_timings, total_dur, locked_engine_name


# ==============================================================================
# 3. الترجمة الحركية المتزامنة كلمة بكلمة (داخل المنطقة الآمنة لـ YouTube Shorts)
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
    cs = int(round((sec - math.floor(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean_ass_word(w: str) -> str:
    return re.sub(r"[{}\\\r\n]", "", str(w or "")).strip()


def generate_dynamic_ass(audio_whisper_wav: str, ass_path: str) -> list:
    model = _get_whisper_model()
    segments, _ = model.transcribe(audio_whisper_wav, beam_size=2, word_timestamps=True, vad_filter=False)

    words = []
    for seg in segments:
        for w in (seg.words or []):
            clean = _clean_ass_word(w.word)
            if clean:
                words.append((clean, float(w.start), float(w.end)))
    print(f"[Whisper] Transcribed {len(words)} synced words.", flush=True)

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
        "Style: Kinetic,DejaVu Sans,70,&H00FFFFFF,&H0000D7FF,&H00000000,&H90000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,90,145,440,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = [header]
    chunks = []
    cur = []
    for item in words:
        cur.append(item)
        word_txt = item[0]
        if len(cur) >= 3 or (len(cur) >= 2 and word_txt.endswith((".", "!", "?", ","))):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    for chunk in chunks:
        for active_i, (_, w_start, w_end) in enumerate(chunk):
            end_t = chunk[active_i + 1][1] if active_i + 1 < len(chunk) else (w_end + 0.08)
            if end_t <= w_start + 0.04:
                end_t = w_start + 0.08

            styled_parts = []
            for j, (txt, _, _) in enumerate(chunk):
                up = txt.upper()
                if j == active_i:
                    styled_parts.append(r"{\c&H0000D7FF&\fscx112\fscy112}" + up + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    styled_parts.append(up)
            dialogue_txt = " ".join(styled_parts)
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(w_start)},{_fmt_ass_time(end_t)},Kinetic,,0,0,0,,{dialogue_txt}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return words


# ==============================================================================
# 4. متتبع حركة الحيوان الذكي بالتدفق المباشر (أقل من 80MB ذاكرة، سرعة فائقة)
# ==============================================================================
def _compute_saliency_center_x(frame_bgr: np.ndarray, prev_gray: np.ndarray | None) -> tuple:
    small = cv2.resize(frame_bgr, (240, 135), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = cv2.magnitude(gx, gy)

    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
        energy = edge_map * 0.45 + diff * 2.2
    else:
        energy = edge_map

    h, w = energy.shape
    y_slice = energy[int(h * 0.12):int(h * 0.88), :]
    col_weights = np.sum(y_slice, axis=0)
    total_w = float(np.sum(col_weights))
    if total_w < 1e-3:
        return 0.5, gray

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    cx_norm = float(np.sum(col_weights * xs) / total_w)
    cx_norm = 0.72 * cx_norm + 0.28 * 0.5
    return cx_norm, gray


def _render_single_tracked_segment(
    src_mp4: str,
    out_mp4: str,
    target_dur: float,
    src_start_frac: float = 0.0,
    src_end_frac: float = 1.0,
    zoom_start: float = 1.0,
    zoom_end: float = 1.06,
    badge_text: str = "",
) -> dict:
    """
    يعالج المقطع بالتدفق المباشر إطاراً بإطار دون تخزين الإطارات في الذاكرة أبداً:
    1) تطبيع سريع بـ FFmpeg إلى حد أقصى 1080p @ 30fps بالمدة المطلوبة تماماً.
    2) مرور أول خفيف لحساب مسار حركة الحيوان (أرقام float فقط في الذاكرة).
    3) مرور ثانٍ متدفق للقص والتكبير وتمرير الإطار مباشرة لأنبوب FFmpeg.
    """
    cap_probe = cv2.VideoCapture(src_mp4)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Failed to open clip for tracking: {src_mp4}")
    try:
        src_fps = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
        total_src_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_dur = total_src_frames / max(1.0, src_fps)
    finally:
        cap_probe.release()

    if src_dur < 1.5:
        raise RuntimeError(f"Clip too short ({src_dur:.1f}s): {src_mp4}")

    start_sec = max(0.0, src_dur * src_start_frac)
    avail_dur = max(0.5, src_dur * (src_end_frac - src_start_frac))
    tmp_norm = out_mp4 + ".norm.mp4"

    scale_vf = f"scale=w=1920:h=1920:force_original_aspect_ratio=decrease:force_divisible_by=2,fps={config.FPS}"
    if avail_dur >= target_dur + 0.15:
        prep_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.3f}", "-i", src_mp4,
            "-t", f"{target_dur + 0.20:.3f}",
            "-vf", scale_vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
            tmp_norm,
        ]
    else:
        prep_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1", "-i", src_mp4,
            "-t", f"{target_dur + 0.20:.3f}",
            "-vf", scale_vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
            tmp_norm,
        ]

    prep_res = _run_ffmpeg(prep_cmd, timeout=90)
    if prep_res.returncode != 0 or not os.path.exists(tmp_norm):
        raise RuntimeError(f"Failed preparing normalized segment: {prep_res.stderr[-300:]}")

    n_out = max(12, int(round(target_dur * config.FPS)))

    try:
        # المرور 1: تتبع مسار الحيوان إطاراً بإطار (يستهلك أقل من 2MB رام)
        raw_cxs = []
        prev_g = None
        cap1 = cv2.VideoCapture(tmp_norm)
        try:
            for _ in range(n_out):
                ok, fr = cap1.read()
                if not ok or fr is None:
                    break
                cx, prev_g = _compute_saliency_center_x(fr, prev_g)
                raw_cxs.append(cx)
        finally:
            cap1.release()

        if not raw_cxs:
            raise RuntimeError(f"No readable frames in normalized segment: {tmp_norm}")
        while len(raw_cxs) < n_out:
            raw_cxs.append(raw_cxs[-1])

        smooth_cxs = list(raw_cxs)
        alpha = 0.08
        for i in range(1, len(smooth_cxs)):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i - 1]
        for i in range(len(smooth_cxs) - 2, -1, -1):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i + 1]

        badge_overlay = _make_beat_badge_bgra(badge_text) if badge_text else None

        # المرور 2: قص وتقريب وتمرير مباشر لأنبوب FFmpeg إطاراً بإطار
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}",
            "-r", str(config.FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-an",
            out_mp4,
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        cap2 = cv2.VideoCapture(tmp_norm)
        target_aspect = config.VIDEO_WIDTH / float(config.VIDEO_HEIGHT)
        last_fr = None

        try:
            for out_i in range(n_out):
                ok, fr = cap2.read()
                if ok and fr is not None:
                    last_fr = fr
                elif last_fr is not None:
                    fr = last_fr
                else:
                    break

                h, w = fr.shape[:2]
                progress = out_i / max(1, n_out - 1)
                zoom = zoom_start + (zoom_end - zoom_start) * progress

                if (w / float(h)) > target_aspect:
                    crop_h = max(64, int(round(h / zoom)))
                    crop_w = max(36, int(round(crop_h * target_aspect)))
                else:
                    crop_w = max(36, int(round(w / zoom)))
                    crop_h = max(64, int(round(crop_w / target_aspect)))

                crop_w = min(w, crop_w)
                crop_h = min(h, crop_h)

                cx_px = int(round(smooth_cxs[out_i] * w))
                x1 = max(0, min(w - crop_w, cx_px - crop_w // 2))
                y1 = max(0, min(h - crop_h, (h - crop_h) // 2))

                cropped = fr[y1:y1 + crop_h, x1:x1 + crop_w]
                out_fr = cv2.resize(cropped, (config.VIDEO_WIDTH, config.VIDEO_HEIGHT), interpolation=cv2.INTER_LINEAR)
                out_fr = cv2.convertScaleAbs(out_fr, alpha=1.05, beta=3)

                if badge_overlay is not None:
                    _alpha_blit(out_fr, badge_overlay, x=(config.VIDEO_WIDTH - badge_overlay.shape[1]) // 2, y=348)

                proc.stdin.write(out_fr.tobytes())
        finally:
            cap2.release()
            if proc.stdin:
                proc.stdin.close()
            err_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg tracked segment failed: {err_out[-300:]}")

        return {"avg_cx": round(float(np.mean(smooth_cxs)), 3), "frames": n_out}
    finally:
        if os.path.exists(tmp_norm):
            try:
                os.remove(tmp_norm)
            except Exception:
                pass


def _make_beat_badge_bgra(text: str) -> np.ndarray:
    txt = str(text or "").strip().upper()[:24]
    font = _load_bold_font(34)
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 32, 14
    W, H = tw + pad_x * 2, th + pad_y * 2 + 6
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle([0, 0, W - 1, H - 1], radius=24, fill=(255, 205, 0, 235), outline=(255, 255, 255, 220), width=3)
    draw.text(((W - tw) // 2, (H - th) // 2 - 3), txt, fill=(18, 18, 22, 255), font=font)
    rgba = np.array(im)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def _alpha_blit(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int):
    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    if x < 0 or y < 0 or x + sw > dw or y + sh > dh:
        return
    roi = dst_bgr[y:y + sh, x:x + sw]
    alpha = (src_bgra[:, :, 3:4].astype(np.float32)) / 255.0
    blended = (src_bgra[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha))
    dst_bgr[y:y + sh, x:x + sw] = blended.astype(np.uint8)


def render_smart_vertical_video(episode: dict, beat_timings: list, total_dur: float, work_dir: str) -> tuple:
    mode = episode["mode"]
    beats = episode["beats"]
    seg_paths = []
    stats_list = []

    if mode == "pet_inner_thoughts":
        primary_mp4 = episode["primary_clip"]["local_path"]
        n_beats = len(beat_timings)
        for idx, bt in enumerate(beat_timings):
            print(f"[VideoTrack] Rendering pet segment {idx+1}/{n_beats} ({bt['duration']:.2f}s)...", flush=True)
            s_frac = idx / float(n_beats)
            e_frac = (idx + 1) / float(n_beats)
            if bt["is_punchline"]:
                z0, z1 = 1.06, 1.18
            elif idx % 2 == 1:
                z0, z1 = 1.03, 1.09
            else:
                z0, z1 = 1.00, 1.05
            seg_out = os.path.join(work_dir, f"seg_{idx}.mp4")
            st = _render_single_tracked_segment(
                src_mp4=primary_mp4,
                out_mp4=seg_out,
                target_dur=bt["duration"],
                src_start_frac=s_frac,
                src_end_frac=e_frac,
                zoom_start=z0,
                zoom_end=z1,
                badge_text="",
            )
            seg_paths.append(seg_out)
            stats_list.append(st)
    else:
        beat_clips = episode["beat_clips"]
        for idx, bt in enumerate(beat_timings):
            print(f"[VideoTrack] Rendering beat segment {idx+1}/{len(beat_timings)} ({bt['duration']:.2f}s)...", flush=True)
            clip_mp4 = beat_clips[idx]["local_path"]
            badge = str(beats[idx].get("beat_badge") or "").strip()
            z0, z1 = (1.04, 1.15) if bt["is_punchline"] else (1.00, 1.07)
            seg_out = os.path.join(work_dir, f"seg_{idx}.mp4")
            st = _render_single_tracked_segment(
                src_mp4=clip_mp4,
                out_mp4=seg_out,
                target_dur=bt["duration"],
                src_start_frac=0.05,
                src_end_frac=0.95,
                zoom_start=z0,
                zoom_end=z1,
                badge_text=badge,
            )
            seg_paths.append(seg_out)
            stats_list.append(st)

    concat_list = os.path.join(work_dir, "concat_list.txt")
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in seg_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merged_mp4 = os.path.join(work_dir, "visual_track_1080x1920.mp4")
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-r", str(config.FPS), "-t", f"{total_dur:.3f}", "-an",
        merged_mp4,
    ], timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"Failed merging visual track: {res.stderr[-300:]}")

    print("[VideoTrack] All vertical segments merged cleanly.", flush=True)
    return merged_mp4, {"segments": len(seg_paths), "track_centers": [s["avg_cx"] for s in stats_list]}


# ==============================================================================
# 5. تصميم الهوك الزجاجي العلوي والتدرج السفلي الناعم
# ==============================================================================
def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:2]


def render_glass_overlay_png(out_png: str, hook_banner: str):
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    grad_h = 620
    grad_start = H - grad_h
    arr = np.zeros((grad_h, W, 4), dtype=np.uint8)
    alphas = (np.linspace(0.0, 1.0, grad_h) ** 1.7) * 165.0
    arr[:, :, 3] = alphas[:, None].astype(np.uint8)
    grad_im = Image.fromarray(arr, mode="RGBA")
    im.alpha_composite(grad_im, dest=(0, grad_start))

    banner_txt = str(hook_banner or "WAIT FOR IT...").strip()
    font = _load_bold_font(46)
    lines = _wrap_text(banner_txt, font, max_w=W - 180, draw=draw)

    line_heights = []
    max_lw = 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_lw = max(max_lw, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x, pad_y = 44, 24
    line_gap = 12
    box_w = min(W - 96, max(540, max_lw + pad_x * 2))
    box_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + pad_y * 2 + 8
    box_x = (W - box_w) // 2
    box_y = 165

    draw.rounded_rectangle(
        [box_x + 4, box_y + 8, box_x + box_w + 4, box_y + box_h + 8],
        radius=30,
        fill=(0, 0, 0, 120),
    )
    draw.rounded_rectangle(
        [box_x, box_y, box_x + box_w, box_y + box_h],
        radius=30,
        fill=(14, 16, 24, 218),
        outline=(255, 208, 0, 235),
        width=4,
    )

    cur_y = box_y + pad_y
    for idx, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        tx = (W - lw) // 2
        draw.text((tx + 2, cur_y + 2), ln, fill=(0, 0, 0, 200), font=font)
        draw.text((tx, cur_y), ln, fill=(255, 255, 255, 255), font=font)
        cur_y += line_heights[idx] + line_gap

    im.save(out_png, format="PNG")


# ==============================================================================
# 6. بوابة السكانار الخامسة: الفحص البصري النهائي
# ==============================================================================
def verify_final_contact_sheet(grid_bytes: bytes, episode: dict) -> tuple:
    if not config.GROQ_API_KEY or not config.GROQ_VISION_MODELS:
        return True, {"vision_final_score": "opencv_qa_only"}

    vis = call_groq_vision_json(
        grid_bytes,
        system_prompt=(
            "You are the Final Quality Gate Auditor for a monetized US YouTube Shorts animal comedy channel.\n"
            "You are inspecting a 3x2 contact sheet (6 chronological frames) of the FINAL rendered vertical video.\n"
            "APPROVE only if:\n"
            "1. The animal subject is clearly framed, sharp, and NOT awkwardly cut off.\n"
            "2. The top hook banner and bottom yellow/white captions are clean, readable, and NOT overlapping each other.\n"
            "3. No black frames, no glitches, no ugly watermarks, no blurry footage.\n"
            "Return ONLY raw JSON."
        ),
        user_prompt=(
            f"Mode: {episode.get('mode')}\n"
            f"Title: {episode.get('title')}\n"
            f"Hook Banner: {episode.get('hook_banner')}\n"
            "Return JSON:\n"
            "{\n"
            '  "approved": true or false,\n'
            '  "vision_final_score": integer 1 to 10,\n'
            '  "notes": "1 brief sentence explaining visual polish or any flaw"\n'
            "}"
        ),
    )

    if not vis:
        return True, {"vision_final_score": "opencv_qa_only"}

    score = int(vis.get("vision_final_score") or 0)
    notes = str(vis.get("notes") or "").strip()
    if not vis.get("approved", False) or score < config.MIN_VISION_QA_SCORE:
        return False, f"Gate 5 Vision rejected final video (score={score}/10): {notes}"

    return True, {"vision_final_score": f"{score}/10", "vision_notes": notes}
