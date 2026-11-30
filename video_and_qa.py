import datetime
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import wave
import cv2
import numpy as np
from PIL import Image
import config
import brain_and_research as brain
import media_engine as media


def run_cmd(cmd: list, step_name: str, check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "")[-700:]
        raise RuntimeError(f"Command failed during '{step_name}':\n{err_tail}")
    return res


def count_queued_videos() -> int:
    if not os.path.isdir(config.QUEUE_DIR):
        return 0
    return len(glob.glob(os.path.join(config.QUEUE_DIR, "*.mp4")))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "catmeme"


def _fit_box(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple:
    scale = min(max_w / max(1, src_w), max_h / max(1, src_h))
    ow = max(64, int(round(src_w * scale)))
    oh = max(64, int(round(src_h * scale)))
    ow -= ow % 2
    oh -= oh % 2
    return ow, oh


def _write_wav_stereo(data: np.ndarray, out_path: str, sr: int = 44100):
    pcm = (np.clip(data, -0.96, 0.96) * 32767.0).astype(np.int16)
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_skit_beat(
    beat: dict,
    beat_idx: int,
    bg_offset: float,
    bg_master_mp4: str,
    cat_a: dict,
    cat_b: dict,
    episode: dict,
    work_dir: str,
) -> tuple:
    """
    يبني مشهداً مسرحياً كاملاً للقطط بالكروما الخضراء الاحترافية (chromakey + despill)
    فوق خلفية المكان الحقيقية مع تكبير المتحدث النشط وحركة الكاميرا (Punch-Zoom / Shake) وطبقة النصوص.
    """
    dur = float(beat["duration_sec"])
    speaker = beat["speaker"]
    cam_fx = beat.get("camera_fx", "none")
    has_b = cat_b is not None

    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    stage_bottom_y = 1320

    # حساب مقاسات ومواقع الشخصيتين بدقة (تكبير المتحدث النشط + تعتيم خفيف للمستمع)
    if has_b:
        a_active = speaker in ("A", "BOTH")
        b_active = speaker in ("B", "BOTH")
        aw, ah = _fit_box(cat_a["crop_w"], cat_a["crop_h"], 525 if a_active else 455, 650 if a_active else 560)
        bw, bh = _fit_box(cat_b["crop_w"], cat_b["crop_h"], 525 if b_active else 455, 650 if b_active else 560)

        ax = max(14, min(W - aw - 14, 290 - aw // 2))
        ay = max(410, stage_bottom_y - ah)
        bx = max(14, min(W - bw - 14, 790 - bw // 2))
        by = max(410, stage_bottom_y - bh)

        dim_a = "" if a_active else ",colorchannelmixer=rr=0.78:gg=0.78:bb=0.78:aa=1.0"
        dim_b = "" if b_active else ",colorchannelmixer=rr=0.78:gg=0.78:bb=0.78:aa=1.0"
        anchor_a = (ax + aw // 2, ay)
        anchor_b = (bx + bw // 2, by)
    else:
        aw, ah = _fit_box(cat_a["crop_w"], cat_a["crop_h"], 740, 760)
        ax = (W - aw) // 2
        ay = max(410, stage_bottom_y - ah)
        dim_a = ""
        anchor_a = (ax + aw // 2, ay)
        anchor_b = None

    # رسم طبقة النصوص (POV Banner + شارات الأدوار + الحوار) بـ Pillow
    ui_png = os.path.join(work_dir, f"ui_beat_{beat_idx:02d}.png")
    media.render_beat_ui_overlay(
        out_png=ui_png,
        pov_banner=episode["pov_banner"],
        line_text=beat["line"],
        speaker=speaker,
        char_a_label=episode["char_a_label"],
        char_b_label=episode["char_b_label"],
        has_b=has_b,
        cat_a_top_anchor=anchor_a,
        cat_b_top_anchor=anchor_b,
    )

    # تجهيز مدخلات FFmpeg
    inputs = [
        "-ss", f"{bg_offset:.2f}", "-i", bg_master_mp4,
        "-stream_loop", "-1", "-i", cat_a["path"],
    ]
    if has_b:
        inputs.extend(["-stream_loop", "-1", "-i", cat_b["path"]])
        ui_idx = 3
    else:
        ui_idx = 2
    inputs.extend(["-loop", "1", "-r", str(config.FPS), "-i", ui_png])

    # بناء سلسلة الفلاتر: Auto-Sample chromakey + despill + Staging + Camera FX + UI Overlay
    fc_parts = [
        f"[0:v]trim=0:{dur:.3f},setpts=PTS-STARTPTS,fps={config.FPS},scale={W}:{H},setsar=1[bg]",
        (
            f"[1:v]trim=0:{dur:.3f},setpts=PTS-STARTPTS,fps={config.FPS},"
            f"crop={cat_a['crop_w']}:{cat_a['crop_h']}:{cat_a['crop_x']}:{cat_a['crop_y']},"
            f"scale={aw}:{ah}:flags=lanczos,"
            f"format=yuva420p,chromakey={cat_a['hex_color']}:{cat_a['similarity']}:{cat_a['blend']},"
            f"format=rgba,despill=type=green:mix=0.55:expand=0{dim_a}[ca]"
        ),
    ]

    if has_b:
        fc_parts.append(
            f"[2:v]trim=0:{dur:.3f},setpts=PTS-STARTPTS,fps={config.FPS},"
            f"crop={cat_b['crop_w']}:{cat_b['crop_h']}:{cat_b['crop_x']}:{cat_b['crop_y']},"
            f"hflip,scale={bw}:{bh}:flags=lanczos,"
            f"format=yuva420p,chromakey={cat_b['hex_color']}:{cat_b['similarity']}:{cat_b['blend']},"
            f"format=rgba,despill=type=green:mix=0.55:expand=0{dim_b}[cb]"
        )
        # وضع المتحدث النشط في الطبقة الأمامية دائماً
        if speaker == "B":
            fc_parts.append(f"[bg][ca]overlay=x={ax}:y={ay}:shortest=1:format=auto[bg1]")
            fc_parts.append(f"[bg1][cb]overlay=x={bx}:y={by}:shortest=1:format=auto[scene]")
        else:
            fc_parts.append(f"[bg][cb]overlay=x={bx}:y={by}:shortest=1:format=auto[bg1]")
            fc_parts.append(f"[bg1][ca]overlay=x={ax}:y={ay}:shortest=1:format=auto[scene]")
    else:
        fc_parts.append(f"[bg][ca]overlay=x={ax}:y={ay}:shortest=1:format=auto[scene]")

    # تأثيرات الكاميرا الحية (على الخلفية والقطط فقط حتى تبقى النصوص ثابتة ومريحة للعين)
    if cam_fx == "shake":
        fc_parts.append(
            f"[scene]scale=1140:2026:flags=lanczos,"
            f"crop={W}:{H}:x='30+if(lt(t,0.70),18*sin(55*t),0)':y='53+if(lt(t,0.70),14*cos(65*t),0)'[cam]"
        )
    elif cam_fx == "punch_zoom" and dur >= 1.6:
        split_t = round(dur * 0.35, 3)
        fc_parts.append(
            f"[scene]split=2[sc1][sc2];"
            f"[sc1]trim=0:{split_t:.3f},setpts=PTS-STARTPTS[p1];"
            f"[sc2]trim={split_t:.3f}:{dur:.3f},setpts=PTS-STARTPTS,"
            f"scale=1232:2188:flags=lanczos,crop={W}:{H}[p2];"
            f"[p1][p2]concat=n=2:v=1:a=0[cam]"
        )
    else:
        fc_parts.append("[scene]copy[cam]")

    fc_parts.append(
        f"[cam][{ui_idx}:v]overlay=0:0:shortest=1:format=auto,format=yuv420p,setsar=1[vout]"
    )

    out_clip = os.path.join(work_dir, f"beat_{beat_idx:02d}.mp4")
    run_cmd([
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(fc_parts),
        "-map", "[vout]",
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", str(config.FPS),
        "-an",
        out_clip,
    ], f"render_skit_beat_{beat_idx}")

    # استخراج الصوت الحقيقي للقط المتحدث + إضافة مؤثر الميم المطلوب
    sr = 44100
    tmp_a_wav = os.path.join(work_dir, f"aud_a_{beat_idx:02d}.wav")
    tmp_b_wav = os.path.join(work_dir, f"aud_b_{beat_idx:02d}.wav")

    if speaker == "B" and has_b:
        beat_audio = media.extract_cat_beat_audio(cat_b["path"], dur, tmp_b_wav, sr=sr)
    elif speaker == "BOTH" and has_b:
        aud_a = media.extract_cat_beat_audio(cat_a["path"], dur, tmp_a_wav, sr=sr)
        aud_b = media.extract_cat_beat_audio(cat_b["path"], dur, tmp_b_wav, sr=sr)
        beat_audio = np.clip(0.68 * aud_a + 0.52 * aud_b, -0.94, 0.94)
    else:
        beat_audio = media.extract_cat_beat_audio(cat_a["path"], dur, tmp_a_wav, sr=sr)

    # إضافة مؤثر صوتي واقعي عند الحاجة (أو pop خفيف إذا كان مقطع القط صامتاً)
    sfx_name = beat.get("sfx", "none")
    rms_val = float(np.sqrt(np.mean(beat_audio ** 2)))
    if rms_val < 0.004 and sfx_name == "none":
        sfx_name = "pop"
    if sfx_name != "none":
        sfx_mono = media.generate_meme_sfx_array(sfx_name, sr=sr)
        n_copy = min(len(beat_audio), len(sfx_mono))
        gain = 0.58 if sfx_name == "vine_boom" else 0.42
        beat_audio[:n_copy, 0] += sfx_mono[:n_copy] * gain
        beat_audio[:n_copy, 1] += sfx_mono[:n_copy] * gain

    return out_clip, beat_audio


def _opencv_chroma_and_visual_scan(video_path: str, duration: float, beats_count: int) -> tuple:
    """
    الطبقة الرابعة من السكانار:
    - فحص الحدة والحركة وخلو الإطارات من السواد.
    - فحص بقايا الكروما الخضراء (يرفض الفيديو فوراً إذا فشل العزل وبقيت مساحات خضراء).
    - بناء شبكة 6 لقطات (3x2) للمراجعة البصرية النهائية بـ Groq Vision.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV failed to open final rendered video.", None

    try:
        sample_count = 16
        step = max(0.3, (duration - 0.4) / sample_count)
        laps = []
        motions = []
        max_green_ratio = 0.0
        prev_gray = None

        for i in range(sample_count):
            t_sec = min(duration - 0.15, 0.25 + i * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            small = cv2.resize(frame, (360, 640), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 8.0:
                return False, f"Blank/black frame detected at {t_sec:.1f}s.", None

            laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if prev_gray is not None:
                motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray

            # كشف بقايا الكروما الخضراء الفاقعة في المنطقة الوسطى (منطقة القطط)
            mid_zone = small[120:460, :]
            hsv = cv2.cvtColor(mid_zone, cv2.COLOR_BGR2HSV)
            bad_green = (
                (hsv[:, :, 0] >= 46) & (hsv[:, :, 0] <= 78)
                & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 110)
            )
            g_ratio = float(np.mean(bad_green))
            if g_ratio > max_green_ratio:
                max_green_ratio = g_ratio

        if len(laps) < 6:
            return False, "Too few readable frames during OpenCV scan.", None

        avg_lap = float(np.mean(laps))
        avg_motion = float(np.mean(motions)) if motions else 0.0

        if max_green_ratio > config.MAX_GREEN_RESIDUE_RATIO:
            return (
                False,
                f"Chroma-key failure detected (green residue={max_green_ratio:.1%} > {config.MAX_GREEN_RESIDUE_RATIO:.1%}).",
                None,
            )
        if avg_lap < config.MIN_VIDEO_LAPLACIAN:
            return False, f"Low visual sharpness (Laplacian={avg_lap:.1f} < {config.MIN_VIDEO_LAPLACIAN}).", None
        if avg_motion < config.MIN_FINAL_MOTION:
            return False, f"Static video detected (motion={avg_motion:.2f} < {config.MIN_FINAL_MOTION}).", None

        # التقاط 6 لقطات موزعة زمنياً لتكوين شبكة 3x2 لفحص Groq Vision النهائي
        fracs = [0.08, 0.25, 0.42, 0.58, 0.75, 0.91]
        thumbs = []
        for frac in fracs:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.2, duration * frac) * 1000.0)
            ok, fr = cap.read()
            if ok and fr is not None:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                thumbs.append(Image.fromarray(rgb).resize((320, 568), Image.Resampling.LANCZOS))

        grid_bytes = None
        if len(thumbs) == 6:
            sheet = Image.new("RGB", (960, 1136), (12, 12, 12))
            for idx, im in enumerate(thumbs):
                sheet.paste(im, ((idx % 3) * 320, (idx // 3) * 568))
            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=82)
            grid_bytes = buf.getvalue()

        metrics = {
            "avg_laplacian": round(avg_lap, 1),
            "avg_motion": round(avg_motion, 2),
            "max_green_residue": round(max_green_ratio, 4),
        }
        return True, metrics, grid_bytes
    finally:
        cap.release()


def qa_scan_video(video_path: str, episode: dict) -> tuple:
    """السكانار الشامل (6 طبقات) المخصص لفيديوهات POV Cat Memes."""
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 250_000:
        return False, "Rendered file missing or too small (<250 KB)."

    # 1. الفحص التقني عبر FFprobe
    probe = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-show_entries", "stream=codec_type,width,height,duration",
        "-of", "json", video_path,
    ], "qa_ffprobe")
    info = json.loads(probe.stdout)
    duration = float(info["format"]["duration"])
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not v_stream or not a_stream:
        return False, "Missing video or audio stream."
    if v_stream.get("width") != config.VIDEO_WIDTH or v_stream.get("height") != config.VIDEO_HEIGHT:
        return False, f"Wrong dimensions: {v_stream.get('width')}x{v_stream.get('height')}."
    if not (config.MIN_DURATION <= duration <= config.MAX_DURATION):
        return False, f"Duration {duration:.1f}s outside target range ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

    v_dur = float(v_stream.get("duration") or duration)
    a_dur = float(a_stream.get("duration") or duration)
    if abs(v_dur - a_dur) > 0.75:
        return False, f"A/V sync mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
    report["duration_sec"] = round(duration, 2)

    # 2. فحص مستوى الصوت الحقيقي (volumedetect)
    vol_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-af", "volumedetect", "-vn", "-f", "null", "-",
    ], "qa_volumedetect", check=False)
    mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    max_m = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    if not mean_m or not max_m:
        return False, "Silent or unreadable audio track."
    mean_db = float(mean_m.group(1))
    max_db = float(max_m.group(1))
    if mean_db < -34.0 or max_db < -12.0:
        return False, f"Audio too quiet (mean={mean_db}dB, max={max_db}dB)."
    report["mean_volume_db"] = mean_db

    # 3. كشف الشاشات السوداء والتجمّد (blackdetect + freezedetect)
    bf_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-vf", f"blackdetect=d=0.30:pix_th=0.08,freezedetect=n=0.002:d={config.MAX_FREEZE_SEC}",
        "-an", "-f", "null", "-",
    ], "qa_black_freeze", check=False)
    stderr_bf = bf_res.stderr or ""
    black_durs = [float(x) for x in re.findall(r"black_duration:([0-9.]+)", stderr_bf)]
    black_ratio = sum(black_durs) / max(1.0, duration)
    if black_ratio > config.MAX_BLACK_RATIO:
        return False, f"Excessive black frames ({black_ratio:.1%} > {config.MAX_BLACK_RATIO:.1%})."

    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", stderr_bf)]
    if freeze_durs and max(freeze_durs) > config.MAX_FREEZE_SEC:
        return False, f"Frozen video detected for {max(freeze_durs):.2f}s (limit {config.MAX_FREEZE_SEC}s)."
    report["black_ratio"] = round(black_ratio, 4)

    # 4. فحص OpenCV للحدة والحركة وبقايا الكروما الخضراء
    cv_ok, cv_data, grid_bytes = _opencv_chroma_and_visual_scan(video_path, duration, len(episode["beats"]))
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    # 5. فحص سلامة البنية والتنويع الدرامي
    if len(episode.get("beats") or []) < 4:
        return False, "Too few comedy beats in skit."
    report["beats_count"] = len(episode["beats"])

    # 6. المراجعة البصرية النهائية عبر Groq Vision
    if grid_bytes:
        vis_ok, vis_info = media.verify_final_contact_sheet(grid_bytes, episode)
        if not vis_ok:
            return False, str(vis_info)
        report.update(vis_info)

    print(
        f"[QA SCANNER 6/6] PASSED | {duration:.1f}s | Lap={report['avg_laplacian']} | "
        f"Motion={report['avg_motion']} | GreenRes={report['max_green_residue']:.2%} | "
        f"Audio={mean_db}dB | Vision={report.get('vision_final_score', 'ok')}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing POV Cat Memes Short Candidate #{run_idx} ===")

        # 1. العقل المدبر المزدوج (كاتب السكيتش + مدقق هندسة النكتة)
        episode = brain.generate_episode()
        beats = episode["beats"]
        total_dur = sum(float(b["duration_sec"]) for b in beats)

        # 2. جلب خلفية المكان الحقيقية النظيفة (بلا حيوانات دخيلة)
        bg_master_mp4 = os.path.join(work_dir, "bg_master.mp4")
        media.fetch_clean_scene_background(
            bg_queries=episode["background_queries"],
            theme=episode["pov_banner"],
            total_dur=total_dur,
            out_bg_mp4=bg_master_mp4,
            work_dir=work_dir,
        )

        # 3. جلب وتخزين مقاطع الكروما الخضراء المطلوبة للمشاعر المستخدمة في الحلقة
        needed_emotions = set()
        for b in beats:
            needed_emotions.add(b["emotion_a"])
            if b["emotion_b"] != "none":
                needed_emotions.add(b["emotion_b"])

        cat_assets = {}
        for emo in sorted(needed_emotions):
            cat_assets[emo] = media.get_cat_meme_asset(emo, work_dir)

        # 4. بناء كل مشهد مع الكروما الاحترافية وحركة الكاميرا والصوت الحقيقي للقطط
        beat_clips = []
        audio_chunks = []
        bg_cursor = 0.0

        for idx, b in enumerate(beats):
            cat_a = cat_assets[b["emotion_a"]]
            cat_b = cat_assets[b["emotion_b"]] if b["emotion_b"] != "none" else None
            print(
                f"[Editor] Rendering Beat {idx + 1}/{len(beats)} | speaker={b['speaker']} | "
                f"A={b['emotion_a']} | B={b['emotion_b']} | fx={b['camera_fx']} | sfx={b['sfx']} | {b['duration_sec']}s"
            )
            clip_p, aud_chunk = render_skit_beat(
                beat=b,
                beat_idx=idx,
                bg_offset=bg_cursor,
                bg_master_mp4=bg_master_mp4,
                cat_a=cat_a,
                cat_b=cat_b,
                episode=episode,
                work_dir=work_dir,
            )
            beat_clips.append(clip_p)
            audio_chunks.append(aud_chunk)
            bg_cursor += float(b["duration_sec"])

        # 5. دمج المشاهد المرئية بدقة كاملة
        concat_txt = os.path.join(work_dir, "beats_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for cp in beat_clips:
                safe_cp = os.path.abspath(cp).replace("\\", "/")
                f.write(f"file '{safe_cp}'\n")

        silent_video = os.path.join(work_dir, "skit_silent.mp4")
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", silent_video,
        ], "concat_skit_beats")

        # 6. تجميع الصوت الحقيقي للقطط والمؤثرات وتوحيده على معيار يوتيوب -14 LUFS
        sr = 44100
        full_audio = np.vstack(audio_chunks)
        # دعم موسيقى خلفية حقيقية اختيارية إذا أضافها المستخدم لاحقاً في assets/music/
        if os.path.isdir("assets/music"):
            music_files = []
            for ext in ("*.mp3", "*.wav", "*.m4a"):
                music_files.extend(glob.glob(os.path.join("assets/music", ext)))
            if music_files:
                chosen_bgm = music_files[0]
                bgm_wav = os.path.join(work_dir, "user_bgm.wav")
                run_cmd([
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", chosen_bgm,
                    "-t", f"{len(full_audio) / sr:.3f}", "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
                    bgm_wav,
                ], "prepare_user_bgm")
                with wave.open(bgm_wav, "rb") as wf:
                    raw_bgm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                bgm_arr = raw_bgm.reshape(-1, 2)[:len(full_audio)]
                if len(bgm_arr) == len(full_audio):
                    full_audio = np.clip(full_audio + bgm_arr * 0.14, -0.96, 0.96)

        raw_master_wav = os.path.join(work_dir, "master_raw.wav")
        norm_master_wav = os.path.join(work_dir, "master_norm.wav")
        _write_wav_stereo(full_audio, raw_master_wav, sr=sr)

        run_cmd([
            "ffmpeg", "-y", "-i", raw_master_wav,
            "-af", f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=9",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
            norm_master_wav,
        ], "normalize_master_audio")

        # 7. الإخراج النهائي مع شريط تقدم رفيع أسفل الشاشة لرفع نسبة الإكمال
        actual_dur = media.get_media_duration(silent_video)
        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        fc_final = (
            f"color=c=0x00E5FF:s={config.VIDEO_WIDTH}x12:r={config.FPS}:d={actual_dur:.3f}[bar];"
            f"[0:v][bar]overlay=x='-W+W*t/{actual_dur:.3f}':y={config.VIDEO_HEIGHT - 12}:shortest=1,"
            f"format=yuv420p[vout]"
        )
        run_cmd([
            "ffmpeg", "-y",
            "-i", silent_video,
            "-i", norm_master_wav,
            "-filter_complex", fc_final,
            "-map", "[vout]", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(sr), "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "render_final_pov_short")

        # 8. تمرير الفيديو عبر السكانار السداسي الشامل
        passed, qa_result = qa_scan_video(candidate_mp4, episode)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        # 9. اعتماد الفيديو ونقله إلى Ready_To_Publish وتسجيل التاريخ
        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"pov_{ts}_{_slugify(episode.get('topic_fingerprint', episode['title']))}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        metadata = {
            "filename": f"{base_name}.mp4",
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "title": episode["title"],
            "pov_banner": episode["pov_banner"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "scenario_id": episode.get("scenario_id", ""),
            "emotions_used": episode.get("emotions_used", []),
            "topic_fingerprint": episode.get("topic_fingerprint", ""),
            "brain_qa_score": episode.get("brain_qa_score"),
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED READY POV CAT MEME SHORT: {queued_mp4} | Title: {episode['title']}")
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    if config.PAUSE_PIPELINE:
        print("[Pipeline] PAUSE_PIPELINE is enabled. Fast Early-Exit.")
        sys.exit(0)

    existing = count_queued_videos()
    if existing >= config.MAX_QUEUE_SIZE:
        print(
            f"[Pipeline] Queue already full ({existing}/{config.MAX_QUEUE_SIZE}). "
            f"Fast Early-Exit to save GitHub Actions minutes."
        )
        sys.exit(0)

    to_produce = min(config.VIDEOS_PER_RUN, config.MAX_QUEUE_SIZE - existing)
    print(f"[Pipeline] Queue status: {existing}/{config.MAX_QUEUE_SIZE}. Target this run: {to_produce} video(s).")

    produced = 0
    for i in range(1, to_produce + 1):
        success = False
        for attempt in range(1, 3):
            try:
                if produce_and_queue_video(i):
                    produced += 1
                    success = True
                    break
                print(f"[Pipeline] Candidate #{i} blocked by QA Scanner (attempt {attempt}/2); retrying...")
            except Exception as e:
                print(f"[Pipeline] Candidate #{i} error (attempt {attempt}/2): {e}")

        if not success:
            print(f"[Pipeline] Could not produce a QA-approved video for slot #{i} after 2 attempts.")

    shutil.rmtree(config.WORK_DIR, ignore_errors=True)
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} QA-approved POV Cat Memes Short(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
