import asyncio
import base64
import difflib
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
_CF_AGREED_MODELS = set()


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


# ==============================================================================
# 1. محرك الرؤية الحقيقية (Groq Vision إن وجد -> Cloudflare Workers AI Vision)
# ==============================================================================
def has_real_vision() -> bool:
    return bool(config.GROQ_VISION_MODELS) or bool(config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID)


def _call_cloudflare_vision(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    if not (config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID):
        return {}

    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    b64 = base64.b64encode(image_bytes).decode("ascii")

    for model_id in list(config.CLOUDFLARE_VISION_MODELS):
        url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"
        is_llava = "llava" in model_id.lower()

        if is_llava:
            payload = {
                "image": list(image_bytes),
                "prompt": f"{system_prompt}\n\n{user_prompt}\nReturn ONLY raw JSON.",
                "max_tokens": 380,
            }
        else:
            payload = {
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
                "max_tokens": 420,
                "temperature": 0.2,
            }

        for attempt in range(2):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=50)
                if resp.status_code == 200:
                    data = resp.json()
                    res_obj = data.get("result") or {}
                    text_out = ""
                    if isinstance(res_obj, dict):
                        text_out = (
                            res_obj.get("response")
                            or res_obj.get("description")
                            or (res_obj.get("choices", [{}])[0].get("message", {}).get("content") if res_obj.get("choices") else "")
                        )
                    elif isinstance(res_obj, str):
                        text_out = res_obj
                    if text_out:
                        return _extract_json_object(str(text_out))
                else:
                    err_txt = resp.text[:220]
                    # قبول ترخيص Llama 3.2 Vision تلقائياً في أول استخدام على Cloudflare
                    if (not is_llava) and ("agree" in err_txt.lower() or "5016" in err_txt) and model_id not in _CF_AGREED_MODELS:
                        _CF_AGREED_MODELS.add(model_id)
                        print(f"[Vision / CF] Auto-accepting license for {model_id}...")
                        requests.post(url, headers=headers, json={"prompt": "agree"}, timeout=20)
                        continue
                    print(f"[Vision / CF] {model_id} HTTP {resp.status_code}: {err_txt[:130]}")
                    break
            except Exception as e:
                print(f"[Vision / CF] {model_id} note: {str(e)[:110]}")
                break

    return {}


def call_vision_json(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    """يرسل صورة إلى محرك الرؤية الحقيقية (Groq Vision إن توفر ثم Cloudflare AI Vision)."""
    # 1) Groq Vision (إذا كان مفعّلاً في الحساب)
    if config.GROQ_API_KEY and config.GROQ_VISION_MODELS:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        headers = {
            "Authorization": f"Bearer {config.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        dead = []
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
                resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=40)
                if resp.status_code == 200:
                    return _extract_json_object(resp.json()["choices"][0]["message"]["content"])
                if resp.status_code in (400, 403, 404):
                    dead.append(model_name)
            except Exception:
                pass
        for dm in dead:
            if dm in config.GROQ_VISION_MODELS:
                config.GROQ_VISION_MODELS.remove(dm)

    # 2) Cloudflare Workers AI Vision المجاني
    return _call_cloudflare_vision(image_bytes, system_prompt, user_prompt)


# ==============================================================================
# 2. جلب وفحص فيديوهات Pixabay الحقيقية (أولوية للحركة والعفوية بدل 4K الساكن)
# ==============================================================================
def search_pixabay_videos(query: str, per_page: int = 20) -> list:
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
            print(f"[Pixabay] HTTP {resp.status_code} for '{query}'")
            return []
        hits = resp.json().get("hits") or []
    except Exception as e:
        print(f"[Pixabay] Request error for '{query}': {str(e)[:100]}")
        return []

    results = []
    for hit in hits:
        vid_id = str(hit.get("id") or "").strip()
        dur = float(hit.get("duration") or 0)
        vids = hit.get("videos") or {}
        chosen = None
        # قبول دقة HD و SD العفوية الخفيفة وتفادي ملفات 4K الثقيلة قدر الإمكان
        for tier in ("medium", "small", "tiny", "large"):
            info = vids.get(tier) or {}
            url = str(info.get("url") or "").strip()
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if url and w >= 640 and h >= 360:
                chosen = {"url": url, "width": w, "height": h, "tier": tier}
                break
        if not vid_id or not chosen or dur < 4.5:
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
        return os.path.exists(out_path) and os.path.getsize(out_path) > 100_000
    except Exception:
        return False


def quick_clip_quality_check(video_path: str, min_motion: float = 1.0) -> tuple:
    """يفحص الحركة الفعلية للحيوان أولاً مع تسامح واقعي مع الدقة المتوسطة للفيديوهات العفوية."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "Cannot open clip", {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / max(1.0, fps)
        if dur < 4.0 or total_frames < 35:
            return False, f"Too short ({dur:.1f}s)", {}

        laps, motions = [], []
        prev_gray = None
        for frac in (0.10, 0.25, 0.42, 0.58, 0.74, 0.88):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 9.0:
                return False, "Dark/blank frame", {}
            laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if prev_gray is not None:
                motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray

        if len(laps) < 4:
            return False, "Unreadable frames", {}
        avg_lap = float(np.mean(laps))
        avg_mot = float(np.mean(motions)) if motions else 0.0
        if avg_lap < config.MIN_RAW_CLIP_LAPLACIAN:
            return False, f"Too blurry (Lap={avg_lap:.1f})", {}
        if avg_mot < min_motion:
            return False, f"Too static (Motion={avg_mot:.2f} < {min_motion})", {}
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
        fracs = [(0.10, "1"), (0.36, "2"), (0.64, "3"), (0.88, "4")]
        tiles = []
        font = _load_bold_font(22)
        for frac, label in fracs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb).resize((300, 180), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(im)
            draw.rectangle([6, 6, 40, 38], fill=(0, 0, 0))
            draw.text((15, 10), label, fill=(255, 215, 0), font=font)
            tiles.append(im)
        if len(tiles) != 4:
            return None
        sheet = Image.new("RGB", (600, 360), (15, 15, 15))
        for idx, tile in enumerate(tiles):
            sheet.paste(tile, ((idx % 2) * 300, (idx // 2) * 180))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=74)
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
        im = Image.fromarray(rgb).resize((440, 260), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=74)
        return buf.getvalue()
    finally:
        cap.release()


def find_verified_single_pet_clip(animal_name: str, queries: list, seen_ids: set, work_dir: str) -> tuple:
    """
    خاص بنمط اللقطة الواحدة (أسلوب #1):
    ممنوع التأليف الأعمى نهائياً! يشترط وجود Vision حقيقي وحركة واضحة ومتغيرة (action_score >= 8).
    """
    if not has_real_vision():
        print("[Gate 2 / Single Dub] Real Vision unavailable; blocking blind single-clip dubbing.")
        return None, None

    cand_pool = []
    seen_local = set()
    q_list = list(queries)
    random.shuffle(q_list)
    for q in q_list[:3]:
        for item in search_pixabay_videos(q, per_page=18):
            if item["pixabay_id"] in seen_ids or item["pixabay_id"] in seen_local:
                continue
            if item["duration"] < 12.0:
                continue
            seen_local.add(item["pixabay_id"])
            cand_pool.append(item)

    random.shuffle(cand_pool[:10])
    raw_dir = os.path.join(work_dir, "single_pet_candidates")
    os.makedirs(raw_dir, exist_ok=True)

    for cand in cand_pool[:5]:
        local_mp4 = os.path.join(raw_dir, f"pet_{cand['raw_id']}.mp4")
        if not download_pixabay_video(cand["download_url"], local_mp4):
            continue

        # اشتراط حركة قوية لمنع تكرار لقطة الحيوان الجالس الساكن
        ok_cv, msg_cv, stats_cv = quick_clip_quality_check(local_mp4, min_motion=2.2)
        if not ok_cv:
            print(f"[Gate 2 / Single OpenCV] Skipped {cand['pixabay_id']}: {msg_cv}")
            os.remove(local_mp4)
            continue

        board = build_storyboard_2x2(local_mp4)
        if not board:
            os.remove(local_mp4)
            continue

        vis = call_vision_json(
            board,
            system_prompt=(
                "You are a ruthless Comedy Shorts Director inspecting 4 chronological frames (1 -> 4) of an animal clip.\n"
                "REJECT immediately if the animal is just sitting still, sleeping, or barely moving.\n"
                "APPROVE only if the animal is clearly doing a funny, mischievous, clumsy, or changing physical action.\n"
                "NEVER invent actions that are not clearly visible. Return ONLY raw JSON."
            ),
            user_prompt=(
                f"Expected Animal: {animal_name}\n"
                "Return JSON:\n"
                "{\n"
                '  "approved": true or false,\n'
                '  "action_score": integer 1 to 10,\n'
                '  "animal_confirmed": "species",\n'
                '  "frame1_action": "exact visible action in frame 1",\n'
                '  "frame2_action": "exact visible action in frame 2",\n'
                '  "frame3_action": "exact visible action in frame 3",\n'
                '  "frame4_action": "exact visible action in frame 4",\n'
                '  "comedy_angle": "1-sentence relatable funny thought strictly matching what is visible"\n'
                "}"
            ),
        )
        if not vis:
            os.remove(local_mp4)
            continue

        a_score = int(vis.get("action_score") or 0)
        if not vis.get("approved", False) or a_score < 8:
            print(f"[Gate 2 / Single Vision] Rejected {cand['pixabay_id']} (action_score={a_score}/10).")
            os.remove(local_mp4)
            continue

        cand["local_path"] = local_mp4
        cand["cv_stats"] = stats_cv
        print(f"[Gate 2 / Single] APPROVED {cand['pixabay_id']} (Motion={stats_cv['motion']}, Action={a_score}/10)")
        return cand, vis

    return None, None


def find_verified_mashup_clips(animal_entries: list, target_count: int, seen_ids: set, work_dir: str) -> list:
    """
    خاص بنمط دبلجة اللقطات السريعة (أسلوب #2 و #3):
    يجلب 3 إلى 4 لقطات حيوانات مختلفة ومتحركة (4-6 ثوانٍ لكل لقطة) ويفحص كل لقطة بالرؤية لوصف حركتها بدقة.
    """
    mash_dir = os.path.join(work_dir, "mashup_clips")
    os.makedirs(mash_dir, exist_ok=True)
    used_ids = set(seen_ids)
    verified = []

    for entry in animal_entries:
        if len(verified) >= target_count:
            break
        animal_name = entry["animal"]
        queries = list(entry["queries"])
        random.shuffle(queries)
        candidates = search_pixabay_videos(queries[0], per_page=16)
        if len(candidates) < 4 and len(queries) > 1:
            candidates.extend(search_pixabay_videos(queries[1], per_page=12))
        random.shuffle(candidates[:10])

        for cand in candidates[:6]:
            if cand["pixabay_id"] in used_ids:
                continue
            local_mp4 = os.path.join(mash_dir, f"m_{len(verified)}_{cand['raw_id']}.mp4")
            if not download_pixabay_video(cand["download_url"], local_mp4):
                continue

            ok_cv, msg_cv, stats_cv = quick_clip_quality_check(local_mp4, min_motion=1.35)
            if not ok_cv:
                os.remove(local_mp4)
                continue

            obs_text = ""
            if has_real_vision():
                board = build_storyboard_2x2(local_mp4)
                if board:
                    vis = call_vision_json(
                        board,
                        system_prompt=(
                            "You are selecting a 4-second funny animal clip for a fast comedic voiceover mashup.\n"
                            "Reject if the animal is missing, tiny, blurry, watermarked, or totally motionless.\n"
                            "Describe ONLY what is literally visible in 1 short concrete sentence. Return ONLY raw JSON."
                        ),
                        user_prompt=(
                            f"Target animal: {animal_name}\n"
                            'Return JSON: {"approved": true or false, "visible_action": "1 concrete sentence of what the animal is doing", "expression": "2-4 words"}'
                        ),
                    )
                    if vis:
                        if vis.get("approved") is False:
                            print(f"[Gate 2 / Mashup Vision] Rejected {cand['pixabay_id']}: {vis.get('visible_action')}")
                            os.remove(local_mp4)
                            continue
                        obs_text = f"{vis.get('visible_action', '')} (vibe: {vis.get('expression', '')})".strip()

            if not obs_text:
                obs_text = f"Active {animal_name} clip ({cand.get('tags') or animal_name})"

            used_ids.add(cand["pixabay_id"])
            cand["local_path"] = local_mp4
            cand["cv_stats"] = stats_cv
            cand["animal"] = animal_name
            cand["visible_action"] = obs_text
            verified.append(cand)
            print(f"[Gate 2 / Mashup {len(verified)}/{target_count}] {cand['pixabay_id']} ({animal_name}) | {obs_text[:85]}")
            break

    if len(verified) < 3:
        raise RuntimeError(f"Gate 2 Mashup failed: found only {len(verified)} active clips.")
    return verified


def find_verified_beat_clips(beats: list, seen_ids: set, work_dir: str) -> list:
    """خاص بنمط الفضول وتفسير التصرّفات الغريبة (أسلوب #5): يجلب فيديو مطابقاً لكل جملة (5-6 لقطات)."""
    clip_dir = os.path.join(work_dir, "beat_clips")
    os.makedirs(clip_dir, exist_ok=True)
    used_this_ep = set(seen_ids)
    verified_clips = []

    for b_idx, beat in enumerate(beats):
        q_primary = str(beat.get("pixabay_query") or "cat").strip()
        q_fallback = str(beat.get("fallback_query") or q_primary.split()[0]).strip()
        spoken = str(beat.get("spoken_line") or "").strip()

        candidates = search_pixabay_videos(q_primary, per_page=16)
        if len(candidates) < 4 and q_fallback.lower() != q_primary.lower():
            candidates.extend(search_pixabay_videos(q_fallback, per_page=12))
        random.shuffle(candidates[:10])

        chosen_meta = None
        for cand in candidates[:8]:
            if cand["pixabay_id"] in used_this_ep:
                continue
            local_mp4 = os.path.join(clip_dir, f"b{b_idx}_{cand['raw_id']}.mp4")
            if not download_pixabay_video(cand["download_url"], local_mp4):
                continue

            ok_cv, _, stats_cv = quick_clip_quality_check(local_mp4, min_motion=0.95)
            if not ok_cv:
                os.remove(local_mp4)
                continue

            if has_real_vision():
                frame_jpg = extract_mid_frame_jpeg(local_mp4)
                if frame_jpg:
                    vis = call_vision_json(
                        frame_jpg,
                        system_prompt="Check if this animal clip matches the requested visual with no watermarks or baked-in text. Return ONLY raw JSON.",
                        user_prompt=(
                            f"Requested visual: {q_primary}\nLine: {spoken}\n"
                            'Return JSON: {"matches": true or false, "reason": "5 words max"}'
                        ),
                    )
                    if vis and vis.get("matches") is False:
                        print(f"[Gate 2 / Beat {b_idx+1}] Vision rejected {cand['pixabay_id']}: {vis.get('reason')}")
                        os.remove(local_mp4)
                        continue

            used_this_ep.add(cand["pixabay_id"])
            cand["local_path"] = local_mp4
            cand["cv_stats"] = stats_cv
            chosen_meta = cand
            print(f"[Gate 2 / Beat {b_idx+1}] Matched {cand['pixabay_id']} for '{q_primary}' (Motion={stats_cv['motion']})")
            break

        if not chosen_meta:
            raise RuntimeError(f"Gate 2 failed: no verified clip for beat #{b_idx+1} ('{q_primary}').")
        verified_clips.append(chosen_meta)

    return verified_clips


# ==============================================================================
# 3. محرك الصوت الاحترافي + تنويع الشخصيات + موسيقى كوميدية ناعمة (-24dB)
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
        print("[TTS] Loaded Kokoro-82M local neural voice engine.")
    except Exception as e:
        print(f"[TTS] Kokoro-82M init note: {str(e)[:120]}")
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


def _tts_kokoro(text: str, voice: str, out_wav: str, speed: float = 1.09) -> bool:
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
        print(f"[TTS] Kokoro error ({voice}): {str(e)[:110]}")
        return False


def _tts_groq(text: str, model_id: str, out_wav: str) -> bool:
    if not config.GROQ_API_KEY or not model_id:
        return False
    voice = "troy" if "orpheus" in model_id.lower() else "Fritz-PlayAI"
    try:
        resp = requests.post(
            GROQ_SPEECH_URL,
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": model_id, "voice": voice, "input": text, "response_format": "wav"},
            timeout=35,
        )
        if resp.status_code == 200 and len(resp.content) > 4000:
            with open(out_wav, "wb") as f:
                f.write(resp.content)
            return True
        return False
    except Exception:
        return False


def _tts_edge(text: str, voice: str, out_wav: str) -> bool:
    try:
        import edge_tts
        tmp_mp3 = out_wav + ".mp3"

        async def _gen():
            comm = edge_tts.Communicate(text, voice=voice, rate="+8%")
            await comm.save(tmp_mp3)

        asyncio.run(_gen())
        if not os.path.exists(tmp_mp3) or os.path.getsize(tmp_mp3) < 1000:
            return False
        res = _run_ffmpeg(["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "44100", "-ac", "1", out_wav], timeout=30)
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)
        return res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception:
        return False


def _trim_silence_safely(in_wav: str, out_wav: str) -> float:
    """قص لطيف للصمت الميت فقط (-52dB) مع ترك 0.11s أمان في النهاية حتى لا يُبتر أي حرف أبداً."""
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", in_wav,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-50dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.06:start_threshold=-52dB,areverse,"
            "apad=pad_dur=0.11"
        ),
        "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=30)

    if res.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 16_000:
        _run_ffmpeg(["ffmpeg", "-y", "-i", in_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav], timeout=20)

    with wave.open(out_wav, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _make_sfx_arrays(sr: int = 44100) -> tuple:
    n_w = int(sr * 0.20)
    t_w = np.linspace(0.0, 0.20, n_w, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, n_w).astype(np.float32)
    smooth_noise = np.convolve(noise, np.ones(20, dtype=np.float32) / 20.0, mode="same")
    env_w = np.maximum(0.0, np.sin(np.pi * t_w / 0.20)) ** 1.6
    whoosh = smooth_noise * env_w * 0.12

    n_p = int(sr * 0.13)
    t_p = np.linspace(0.0, 0.13, n_p, dtype=np.float32)
    freq_p = 280.0 + 440.0 * (t_p / 0.13)
    phase_p = 2.0 * np.pi * np.cumsum(freq_p) / sr
    env_p = np.exp(-t_p * 26.0) * np.minimum(1.0, t_p / 0.008)
    pop = np.sin(phase_p) * env_p * 0.18
    return whoosh, pop


def _make_playful_pizzicato_bgm(total_samples: int, sr: int = 44100) -> np.ndarray:
    """
    يولّد خلفية موسيقية كوميدية دافئة وناعمة (أسلوب Pizzicato / Marimba خفيف) محلياً دون روابط خارجية
    تعمل على مستوى هادئ (-24dB تحت صوت المتحدث) لكسر الصمت وإضافة حيوية دون أي تشويش.
    """
    bgm = np.zeros(total_samples, dtype=np.float32)
    bpm = 114.0
    step_sec = 60.0 / bpm / 2.0  # eighth notes
    step_samples = int(sr * step_sec)

    # playful comedic pizzicato progression (C -> G -> Am -> F)
    melody_hz = [
        261.63, 0.0, 329.63, 392.00, 329.63, 0.0, 440.00, 392.00,
        196.00, 0.0, 293.66, 392.00, 329.63, 0.0, 293.66, 246.94,
        220.00, 0.0, 329.63, 392.00, 329.63, 0.0, 261.63, 329.63,
        174.61, 0.0, 261.63, 349.23, 329.63, 0.0, 293.66, 0.0,
    ]
    bass_hz = [
        130.81, 0.0, 0.0, 0.0, 130.81, 0.0, 146.83, 0.0,
        98.00,  0.0, 0.0, 0.0, 98.00,  0.0, 110.00, 0.0,
        110.00, 0.0, 0.0, 0.0, 110.00, 0.0, 98.00,  0.0,
        87.31,  0.0, 0.0, 0.0, 98.00,  0.0, 110.00, 0.0,
    ]

    note_len = int(sr * 0.24)
    t_n = np.linspace(0.0, 0.24, note_len, dtype=np.float32)
    env_m = np.minimum(1.0, t_n / 0.006) * np.exp(-t_n * 15.0)
    env_b = np.minimum(1.0, t_n / 0.008) * np.exp(-t_n * 10.0)

    n_steps = (total_samples // step_samples) + 1
    for s_i in range(n_steps):
        pos = s_i * step_samples
        if pos >= total_samples:
            break
        end = min(total_samples, pos + note_len)
        ln = end - pos

        fm = melody_hz[s_i % len(melody_hz)]
        if fm > 0:
            wave_m = (
                np.sin(2.0 * np.pi * fm * t_n[:ln])
                + 0.22 * np.sin(2.0 * np.pi * (fm * 2.0) * t_n[:ln])
            ) * env_m[:ln]
            bgm[pos:end] += wave_m * 0.036

        fb = bass_hz[s_i % len(bass_hz)]
        if fb > 0:
            wave_b = (
                np.sin(2.0 * np.pi * fb * t_n[:ln])
                + 0.15 * np.sin(2.0 * np.pi * (fb * 2.0) * t_n[:ln])
            ) * env_b[:ln]
            bgm[pos:end] += wave_b * 0.042

    # تنعيم دخول وخروج الموسيقى
    fade = min(int(sr * 0.4), total_samples // 4)
    if fade > 0:
        bgm[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        bgm[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return bgm


def build_beat_synced_audio(beats: list, mode: str, work_dir: str) -> tuple:
    """
    يولّد صوتاً حيوياً لكل جملة (مع تنويع شخصية الصوت لكل حيوان في نمط Mashup)،
    يفصل صوت Whisper النقي عن الموسيقى لضمان توقيت دقيق 100%، ثم يمزج موسيقى كوميدية ناعمة ومؤثرات انتقال.
    """
    sr = 44100
    kokoro_pool = list(config.KOKORO_VOICES_BY_MODE.get(mode, ["af_heart", "am_adam"]))
    random.shuffle(kokoro_pool)
    edge_pool = list(config.EDGE_TTS_VOICES_BY_MODE.get(mode, ["en-US-EmmaMultilingualNeural"]))
    random.shuffle(edge_pool)
    groq_tts_model = config.GROQ_TTS_MODELS[0] if config.GROQ_TTS_MODELS else ""

    rotate_voices = (mode == "mashup_pet_dubbing")
    locked_engine_name = None
    beat_wavs = []
    beat_timings = []

    tts_dir = os.path.join(work_dir, "tts_beats")
    os.makedirs(tts_dir, exist_ok=True)

    for idx, beat in enumerate(beats):
        line_text = re.sub(r"\s+", " ", str(beat.get("spoken_line") or "")).strip()
        if not line_text:
            raise RuntimeError(f"Empty spoken_line in beat #{idx+1}")

        k_voice = kokoro_pool[idx % len(kokoro_pool)] if rotate_voices else kokoro_pool[0]
        e_voice = edge_pool[idx % len(edge_pool)] if rotate_voices else edge_pool[0]
        speed = 1.11 if rotate_voices else 1.08

        raw_wav = os.path.join(tts_dir, f"raw_{idx}.wav")
        clean_wav = os.path.join(tts_dir, f"clean_{idx}.wav")

        engine_map = {
            "kokoro": lambda: _tts_kokoro(line_text, k_voice, raw_wav, speed=speed),
            "groq_tts": lambda: _tts_groq(line_text, groq_tts_model, raw_wav),
            "edge_tts": lambda: _tts_edge(line_text, e_voice, raw_wav),
        }

        if locked_engine_name is None:
            for ename in ("kokoro", "groq_tts", "edge_tts"):
                if engine_map[ename]():
                    locked_engine_name = ename
                    print(f"[TTS] Locked voice engine: {ename} (mode={mode}, rotate_voices={rotate_voices})")
                    break
            if locked_engine_name is None:
                raise RuntimeError("All 3 TTS engines failed.")
        else:
            if not engine_map[locked_engine_name]():
                for ename in ("kokoro", "edge_tts", "groq_tts"):
                    if ename != locked_engine_name and engine_map[ename]():
                        break
                if not os.path.exists(raw_wav):
                    raise RuntimeError(f"TTS failed on beat #{idx+1}")

        _trim_silence_safely(raw_wav, clean_wav)
        beat_wavs.append(clean_wav)

    whoosh, pop = _make_sfx_arrays(sr)
    gap_samples = int(sr * (0.14 if rotate_voices else 0.08))
    end_pad_samples = int(sr * 0.45)

    segments = []
    cursor_sec = 0.0
    for idx, wav_path in enumerate(beat_wavs):
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        seg_dur = len(arr) / float(sr)

        tail_gap = (gap_samples / float(sr)) if idx < len(beat_wavs) - 1 else (end_pad_samples / float(sr))
        start_sec = cursor_sec
        end_sec = cursor_sec + seg_dur + tail_gap
        beat_timings.append({
            "index": idx,
            "start": round(start_sec, 3),
            "end": round(end_sec, 3),
            "duration": round(end_sec - start_sec, 3),
            "is_punchline": bool(beats[idx].get("is_punchline", idx == len(beat_wavs) - 1)),
        })
        segments.append(arr)
        segments.append(np.zeros(gap_samples if idx < len(beat_wavs) - 1 else end_pad_samples, dtype=np.float32))
        cursor_sec = end_sec

    voice_only = np.concatenate(segments)

    # حفظ مسار الصوت النقي (بدون موسيقى) لاستخراجه في Whisper بدقة مثالية
    voice_clean_wav = os.path.join(work_dir, "voice_only_clean.wav")
    _write_float_wav(np.clip(voice_only, -0.98, 0.98), sr, voice_clean_wav)

    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")
    _run_ffmpeg([
        "ffmpeg", "-y", "-i", voice_clean_wav,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], timeout=40)

    # مزج الموسيقى الكوميدية الناعمة + مؤثرات الانتقال في المسار الرئيسي فقط
    bgm = _make_playful_pizzicato_bgm(len(voice_only), sr)
    mixed = voice_only + bgm

    for idx, bt in enumerate(beat_timings):
        if idx > 0:
            pos = max(0, int(bt["start"] * sr) - int(sr * 0.09))
            sfx = pop if bt["is_punchline"] else whoosh
            end_pos = min(len(mixed), pos + len(sfx))
            mixed[pos:end_pos] += sfx[:end_pos - pos]

    mixed = np.clip(np.nan_to_num(mixed, nan=0.0), -0.98, 0.98)
    raw_mix_wav = os.path.join(work_dir, "voice_bgm_sfx_raw.wav")
    _write_float_wav(mixed, sr, raw_mix_wav)

    audio_master = os.path.join(work_dir, "audio_master.wav")
    res_m = _run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_mix_wav,
        "-af", f"highpass=f=80,acompressor=threshold=-18dB:ratio=2.4:attack=10:release=120,loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=9",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        audio_master,
    ], timeout=60)
    if res_m.returncode != 0:
        raise RuntimeError(f"Audio mastering failed: {res_m.stderr[-300:]}")

    return audio_master, audio_whisper, beat_timings, round(cursor_sec, 3), locked_engine_name


# ==============================================================================
# 4. الترجمة الحركية بمطابقة نص السكربت الأصلي مع توقيت Whisper (صفر أخطاء إملائية)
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


def _norm_token(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _align_script_words_to_whisper(whisper_words: list, script_text: str) -> list:
    """يأخذ التوقيت الدقيق من Whisper ويثبّت الإملاء الحرفي من السكربت الأصلي لمنع أخطاء مثل BEAT بدل BEAK."""
    script_tokens = [_clean_ass_word(w) for w in str(script_text or "").split() if _clean_ass_word(w)]
    if not script_tokens or len(whisper_words) < 5:
        return whisper_words

    w_norm = [_norm_token(w[0]) for w in whisper_words]
    s_norm = [_norm_token(w) for w in script_tokens]

    sm = difflib.SequenceMatcher(None, w_norm, s_norm, autojunk=False)
    aligned = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for wi, si in zip(range(i1, i2), range(j1, j2)):
                aligned.append((script_tokens[si], whisper_words[wi][1], whisper_words[wi][2]))
        elif tag == "replace":
            t_start = whisper_words[i1][1]
            t_end = whisper_words[i2 - 1][2]
            n_rep = max(1, j2 - j1)
            span = max(0.12, t_end - t_start)
            step = span / n_rep
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], t_start + k * step, t_start + (k + 1) * step))
        elif tag == "insert":
            prev_end = aligned[-1][2] if aligned else (whisper_words[0][1] if whisper_words else 0.0)
            next_start = whisper_words[i1][1] if i1 < len(whisper_words) else (prev_end + 0.25)
            span = max(0.10, next_start - prev_end)
            n_ins = max(1, j2 - j1)
            step = span / n_ins
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], prev_end + k * step, prev_end + (k + 1) * step))
        # tag == "delete": تجاهل أي كلمة ضوضاء زائدة التقطها Whisper خارج السكربت

    return aligned if len(aligned) >= int(len(script_tokens) * 0.7) else whisper_words


def generate_dynamic_ass(audio_whisper_wav: str, ass_path: str, script_text: str = "") -> list:
    model = _get_whisper_model()
    segments, _ = model.transcribe(audio_whisper_wav, beam_size=2, word_timestamps=True, vad_filter=False)

    raw_words = []
    for seg in segments:
        for w in (seg.words or []):
            clean = _clean_ass_word(w.word)
            if clean:
                raw_words.append((clean, float(w.start), float(w.end)))

    words = _align_script_words_to_whisper(raw_words, script_text)
    print(f"[Whisper] Aligned {len(words)} exact script words (raw={len(raw_words)}).", flush=True)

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
        "Style: Kinetic,DejaVu Sans,68,&H00FFFFFF,&H0000D7FF,&H00000000,&H90000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,90,145,450,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = [header]
    chunks, cur = [], []
    for item in words:
        cur.append(item)
        if len(cur) >= 3 or (len(cur) >= 2 and item[0].endswith((".", "!", "?", ","))):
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
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(w_start)},{_fmt_ass_time(end_t)},Kinetic,,0,0,0,,{' '.join(styled_parts)}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return words


# ==============================================================================
# 5. متتبع حركة الحيوان بالتدفق المباشر (أقل من 80MB ذاكرة، سرعة فائقة)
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
    return 0.72 * cx_norm + 0.28 * 0.5, gray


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
    cap_probe = cv2.VideoCapture(src_mp4)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Failed to open clip: {src_mp4}")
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
            raise RuntimeError(f"No readable frames in {tmp_norm}")
        while len(raw_cxs) < n_out:
            raw_cxs.append(raw_cxs[-1])

        smooth_cxs = list(raw_cxs)
        alpha = 0.08
        for i in range(1, len(smooth_cxs)):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i - 1]
        for i in range(len(smooth_cxs) - 2, -1, -1):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i + 1]

        badge_overlay = _make_beat_badge_bgra(badge_text) if badge_text else None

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
                    _alpha_blit(out_fr, badge_overlay, x=(config.VIDEO_WIDTH - badge_overlay.shape[1]) // 2, y=342)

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
    font = _load_bold_font(32)
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 30, 13
    W, H = tw + pad_x * 2, th + pad_y * 2 + 6
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle([0, 0, W - 1, H - 1], radius=24, fill=(255, 205, 0, 235), outline=(255, 255, 255, 220), width=3)
    draw.text(((W - tw) // 2, (H - th) // 2 - 3), txt, fill=(18, 18, 22, 255), font=font)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA)


def _alpha_blit(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int):
    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    if x < 0 or y < 0 or x + sw > dw or y + sh > dh:
        return
    roi = dst_bgr[y:y + sh, x:x + sw]
    alpha = (src_bgra[:, :, 3:4].astype(np.float32)) / 255.0
    dst_bgr[y:y + sh, x:x + sw] = (src_bgra[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def render_smart_vertical_video(episode: dict, beat_timings: list, total_dur: float, work_dir: str) -> tuple:
    mode = episode["mode"]
    beats = episode["beats"]
    seg_paths, stats_list = [], []

    if mode == "active_single_dub":
        primary_mp4 = episode["primary_clip"]["local_path"]
        n_beats = len(beat_timings)
        # زوم مستمر ناعم بدون ارتدادات مزعجة + تقريب قفلة كوميدي في آخر جملة فقط
        for idx, bt in enumerate(beat_timings):
            print(f"[VideoTrack] Single-Dub segment {idx+1}/{n_beats} ({bt['duration']:.2f}s)...", flush=True)
            s_frac = idx / float(n_beats)
            e_frac = (idx + 1) / float(n_beats)
            if bt["is_punchline"]:
                z0, z1 = 1.12, 1.20
            else:
                z0 = 1.00 + idx * 0.025
                z1 = z0 + 0.025
            seg_out = os.path.join(work_dir, f"seg_{idx}.mp4")
            st = _render_single_tracked_segment(
                src_mp4=primary_mp4,
                out_mp4=seg_out,
                target_dur=bt["duration"],
                src_start_frac=s_frac,
                src_end_frac=e_frac,
                zoom_start=z0,
                zoom_end=z1,
            )
            seg_paths.append(seg_out)
            stats_list.append(st)
    else:
        # يشمل mashup_pet_dubbing (3-4 حيوانات مختلفة) و weird_behavior_hook (5-6 لقطات سريعة)
        beat_clips = episode["beat_clips"]
        for idx, bt in enumerate(beat_timings):
            print(f"[VideoTrack] {mode} segment {idx+1}/{len(beat_timings)} ({bt['duration']:.2f}s)...", flush=True)
            clip_mp4 = beat_clips[idx]["local_path"]
            badge = str(beats[idx].get("beat_badge") or "").strip()
            z0, z1 = (1.05, 1.16) if bt["is_punchline"] else (1.00, 1.07)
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

    return merged_mp4, {"segments": len(seg_paths), "track_centers": [s["avg_cx"] for s in stats_list]}


# ==============================================================================
# 6. الهوك الزجاجي العلوي والتظليل المتدرج السفلي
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
    arr[:, :, 3] = ((np.linspace(0.0, 1.0, grad_h) ** 1.7) * 165.0)[:, None].astype(np.uint8)
    im.alpha_composite(Image.fromarray(arr, mode="RGBA"), dest=(0, grad_start))

    banner_txt = str(hook_banner or "WAIT FOR IT...").strip().upper()
    font = _load_bold_font(44)
    lines = _wrap_text(banner_txt, font, max_w=W - 180, draw=draw)

    line_heights, max_lw = [], 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_lw = max(max_lw, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x, pad_y, line_gap = 42, 22, 10
    box_w = min(W - 96, max(520, max_lw + pad_x * 2))
    box_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + pad_y * 2 + 8
    box_x = (W - box_w) // 2
    box_y = 160

    draw.rounded_rectangle([box_x + 4, box_y + 8, box_x + box_w + 4, box_y + box_h + 8], radius=28, fill=(0, 0, 0, 120))
    draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=28, fill=(14, 16, 24, 220), outline=(255, 208, 0, 235), width=4)

    cur_y = box_y + pad_y
    for idx, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=font)
        tx = (W - (bb[2] - bb[0])) // 2
        draw.text((tx + 2, cur_y + 2), ln, fill=(0, 0, 0, 200), font=font)
        draw.text((tx, cur_y), ln, fill=(255, 255, 255, 255), font=font)
        cur_y += line_heights[idx] + line_gap

    im.save(out_png, format="PNG")


# ==============================================================================
# 7. الفحص البصري النهائي لشبكة 6 لقطات عبر الرؤية الحقيقية
# ==============================================================================
def verify_final_contact_sheet(grid_bytes: bytes, episode: dict) -> tuple:
    if not has_real_vision():
        return True, {"vision_final_score": "opencv_qa_only"}

    vis = call_vision_json(
        grid_bytes,
        system_prompt=(
            "You are the Final Quality Gate Auditor for a monetized US YouTube Shorts animal comedy channel.\n"
            "Inspect this 3x2 contact sheet (6 frames of the final vertical video).\n"
            "APPROVE if the animals are clearly visible, captions & banner are legible and non-overlapping, and there are no glitches.\n"
            "Note: Candid/moderate resolution animal clips are totally acceptable if lively and clear. Return ONLY raw JSON."
        ),
        user_prompt=(
            f"Mode: {episode.get('mode')}\nTitle: {episode.get('title')}\nHook: {episode.get('hook_banner')}\n"
            'Return JSON: {"approved": true or false, "vision_final_score": integer 1 to 10, "notes": "1 brief sentence"}'
        ),
    )
    if not vis:
        return True, {"vision_final_score": "vision_temp_skipped"}

    score = int(vis.get("vision_final_score") or 0)
    notes = str(vis.get("notes") or "").strip()
    if not vis.get("approved", False) or score < config.MIN_VISION_QA_SCORE:
        return False, f"Gate 5 Vision rejected video (score={score}/10): {notes}"

    return True, {"vision_final_score": f"{score}/10", "vision_notes": notes}
