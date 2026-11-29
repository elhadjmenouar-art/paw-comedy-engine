import datetime
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import cv2
import numpy as np
import config
import brain_and_research as brain
import media_engine as media


def run_cmd(cmd: list, step_name: str, check: bool = True) -> subprocess.CompletedProcess:
    """يشغّل أوامر FFmpeg/FFprobe ويطبع سبب الخطأ الدقيق فقط عند الفشل."""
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
    return slug[:36] or "episode"


def _compute_shot_durations(beats: list, beat_durations: list, target_total_dur: float) -> list:
    """يحسب مدة كل لقطة بإيقاع متغير (سريع جداً في الهوك، متوازن في الوسط، ومؤثر في النهاية)."""
    plan = []
    for beat, b_dur in zip(beats, beat_durations):
        shots = beat["shots"]
        n = len(shots)
        pace = str(beat.get("pace", "normal")).lower()

        if pace == "hook" and n == 3:
            weights = [0.27, 0.34, 0.39]
        elif pace == "punchline" and n == 3:
            weights = [0.29, 0.31, 0.40]
        elif pace == "hook" and n == 2:
            weights = [0.42, 0.58]
        else:
            weights = [1.0 / n] * n

        for idx, sh in enumerate(shots):
            dur = max(0.80, b_dur * weights[idx])
            plan.append({
                "image_prompt": sh["image_prompt"],
                "shot_type": str(sh.get("shot_type", "normal")).lower(),
                "snap_zoom": bool(sh.get("snap_zoom", False)),
                "pace": pace,
                "duration": dur,
            })

    # موازنة مجموع مدد اللقطات ليطابق المدة الفعلية للصوت المعاير بدقة
    if plan:
        cur_sum = sum(item["duration"] for item in plan)
        diff = target_total_dur - cur_sum
        if abs(diff) > 0.01:
            if diff > 0:
                plan[-1]["duration"] += diff
            else:
                ratio = target_total_dur / max(0.1, cur_sum)
                for item in plan:
                    item["duration"] = max(0.75, item["duration"] * ratio)

    return plan


def _build_master_audio(beat_wavs: list, work_dir: str) -> tuple:
    """يدمج الجمل الصوتية بسلاسة مع ذيل أمان ومعايرة بث قياسية (-16 LUFS) وموسيقى اختيارية."""
    voice_master = os.path.join(work_dir, "voice_master.wav")
    inputs = []
    filter_parts = []
    for idx, wav_p in enumerate(beat_wavs):
        inputs.extend(["-i", wav_p])
        filter_parts.append(f"[{idx}:a]")

    concat_fc = (
        "".join(filter_parts)
        + f"concat=n={len(beat_wavs)}:v=0:a=1,"
        + "apad=pad_dur=0.35,"
        + "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    )

    run_cmd([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", concat_fc,
        "-map", "[aout]",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        voice_master,
    ], "build_voice_master")

    voice_dur = media.get_audio_duration(voice_master)

    # دعم تلقائي اختياري لموسيقى خلفية (CC0) إذا وُجدت داخل assets/music/
    music_files = []
    if os.path.isdir("assets/music"):
        for ext in ("*.mp3", "*.wav", "*.m4a"):
            music_files.extend(glob.glob(os.path.join("assets/music", ext)))

    if not music_files:
        return voice_master, voice_master, voice_dur

    bgm_path = random.choice(music_files)
    mixed_audio = os.path.join(work_dir, "mixed_master.wav")
    fade_start = max(0.0, voice_dur - 1.2)

    mix_fc = (
        f"[1:a]volume=0.11,afade=t=in:st=0:d=0.4,afade=t=out:st={fade_start:.2f}:d=1.1[bgm];"
        f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11[mix]"
    )
    res = run_cmd([
        "ffmpeg", "-y",
        "-i", voice_master,
        "-stream_loop", "-1", "-i", bgm_path,
        "-filter_complex", mix_fc,
        "-map", "[mix]",
        "-t", f"{voice_dur:.3f}",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        mixed_audio,
    ], "mix_bgm", check=False)

    if res.returncode == 0 and os.path.exists(mixed_audio):
        print(f"[Audio] Mixed optional background track: {os.path.basename(bgm_path)}")
        return voice_master, mixed_audio, voice_dur

    return voice_master, voice_master, voice_dur


def build_shot_clip(image_path: str, out_clip: str, shot_cfg: dict, shot_idx: int):
    """يحول الصورة إلى مقطع متحرك سريع (Zoom / Pan / Snap Punch-in) بأداء عالٍ على CPU."""
    duration = float(shot_cfg["duration"])
    frames = max(6, int(round(duration * config.FPS)))
    denom = max(1, frames - 1)
    is_snap = bool(shot_cfg.get("snap_zoom", False))
    shot_type = shot_cfg.get("shot_type", "normal")

    if is_snap:
        # حيلة التقريب المفاجئ (Snap Punch-in) في لحظة النكتة لرفع التفاعل الكوميدي
        snap_frame = max(2, int(frames * 0.35))
        zoom_expr = f"1.03+0.20*gte(on,{snap_frame})+0.04*(on/{denom})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    else:
        mode = shot_idx % 4
        if mode == 0:
            # تقريب ناعم
            zoom_expr = f"1.00+0.13*(on/{denom})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif mode == 1:
            # إبعاد ناعم
            zoom_expr = f"1.13-0.13*(on/{denom})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif mode == 2:
            # مسح أفقي من اليسار لليمين مع تقريب خفيف
            zoom_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*(on/{denom})"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            # مسح أفقي من اليمين لليسار مع تقريب خفيف
            zoom_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*(1-(on/{denom}))"
            y_expr = "ih/2-(ih/zoom/2)"

    filters = [
        "scale=1440:2560:force_original_aspect_ratio=increase:flags=lanczos",
        "crop=1440:2560",
        (
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}'"
            f":d={frames}:s={config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}:fps={config.FPS}"
        ),
    ]

    # لمسة لونية سينمائية خفيفة لتمييز لقطات "أدلة مسرح الجريمة" (Flashback)
    if shot_type == "flashback":
        filters.append("eq=contrast=1.08:saturation=0.78:brightness=-0.02")
        filters.append("fade=t=in:st=0:d=0.07")

    filters.extend(["format=yuv420p", "setsar=1"])
    vf = ",".join(filters)

    run_cmd([
        "ffmpeg", "-y",
        "-i", image_path,
        "-vf", vf,
        "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", str(config.FPS),
        "-an",
        out_clip,
    ], f"build_shot_{shot_idx}")


def _check_captions_in_first_5s(ass_path: str) -> bool:
    if not os.path.exists(ass_path):
        return False
    pattern = re.compile(r"^Dialogue:\s*\d+,(\d+):(\d+):(\d+)\.(\d+),")
    with open(ass_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line)
            if m:
                h, mn, sec, cs = map(int, m.groups())
                start_sec = h * 3600 + mn * 60 + sec + cs / 100.0
                if start_sec <= 5.0:
                    return True
    return False


def _opencv_visual_scan(video_path: str, duration: float) -> tuple:
    """فحص OpenCV: يقيس الحدة البصرية (Laplacian) والحركة الفعلية عبر عينات من الفيديو النهائي."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open rendered video."

    try:
        sample_count = 16
        step = max(0.3, (duration - 0.4) / sample_count)
        laplacians = []
        motion_diffs = []
        prev_gray = None

        for i in range(sample_count):
            t_sec = min(duration - 0.15, 0.2 + i * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            std_val = float(gray.std())
            if std_val < 7.0:
                return False, f"Blank/solid frame detected at {t_sec:.1f}s (std={std_val:.1f})."

            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            laplacians.append(lap)

            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                motion_diffs.append(diff)
            prev_gray = gray

        if len(laplacians) < 6:
            return False, "Too few readable video frames during OpenCV scan."

        avg_lap = float(np.mean(laplacians))
        avg_motion = float(np.mean(motion_diffs)) if motion_diffs else 0.0

        if avg_lap < config.MIN_VIDEO_LAPLACIAN:
            return False, f"Low visual sharpness (Laplacian={avg_lap:.1f} < {config.MIN_VIDEO_LAPLACIAN})."
        if avg_motion < 1.2:
            return False, f"Static/frozen video motion detected (avg_diff={avg_motion:.2f})."

        return True, {"avg_laplacian": round(avg_lap, 1), "avg_motion": round(avg_motion, 2)}
    finally:
        cap.release()


def qa_scan_video(video_path: str, ass_path: str, work_dir: str) -> tuple:
    """السكانار الشامل (5 طبقات): يمنع اعتماد أي فيديو رديء أو صامت أو مقصوص أو متجمّد."""
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 200_000:
        return False, "File missing or too small (<200 KB)."

    # 1. الفحص التقني عبر FFprobe (الأبعاد، المدة، المسارات، والتزامن)
    probe = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-show_entries", "stream=codec_type,codec_name,width,height,duration",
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
        return False, f"Duration {duration:.1f}s outside Shorts safe range ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

    v_dur = float(v_stream.get("duration") or duration)
    a_dur = float(a_stream.get("duration") or duration)
    if abs(v_dur - a_dur) > 0.75:
        return False, f"Audio/Video duration mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."

    report["duration_sec"] = round(duration, 2)

    # 2. فحص مستوى الصوت وسلامته (volumedetect)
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

    # 3. كشف الشاشات السوداء وتجمّد الإطارات (blackdetect + freezedetect)
    bf_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-vf", f"blackdetect=d=0.35:pix_th=0.08,freezedetect=n=0.002:d={config.MAX_FREEZE_SEC}",
        "-an", "-f", "null", "-",
    ], "qa_black_freeze", check=False)
    stderr_bf = bf_res.stderr or ""

    black_durs = [float(x) for x in re.findall(r"black_duration:([0-9.]+)", stderr_bf)]
    black_ratio = sum(black_durs) / max(1.0, duration)
    if black_ratio > config.MAX_BLACK_RATIO:
        return False, f"Excessive black screen ratio ({black_ratio:.1%} > {config.MAX_BLACK_RATIO:.1%})."

    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", stderr_bf)]
    if freeze_durs and max(freeze_durs) > config.MAX_FREEZE_SEC:
        return False, f"Frozen frame detected for {max(freeze_durs):.2f}s (limit {config.MAX_FREEZE_SEC}s)."

    report["black_ratio"] = round(black_ratio, 4)

    # 4. فحص الحدة والحركة عبر OpenCV (Laplacian + Motion)
    cv_ok, cv_data = _opencv_visual_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    # 5. فحص الترجمة والصوت النهائي ونظافة النهاية عبر Faster-Whisper
    if not _check_captions_in_first_5s(ass_path):
        return False, "No active captions found in the first 5 seconds."

    qa_wav = os.path.join(work_dir, "qa_final_audio.wav")
    run_cmd([
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", qa_wav,
    ], "qa_extract_audio")

    final_words = media.transcribe_words(qa_wav)
    if len(final_words) < 25:
        return False, f"Transcribed speech too short ({len(final_words)} words)."

    first_start = final_words[0][1]
    last_end = final_words[-1][2]

    if first_start > 4.5:
        return False, f"Speech starts too late ({first_start:.2f}s > 4.5s)."
    if last_end > duration - 0.05:
        return False, f"Abrupt audio cut at ending (last word ends at {last_end:.2f}s / {duration:.2f}s)."
    if duration - last_end > 3.0:
        return False, f"Dead silence at ending ({duration - last_end:.2f}s trailing silence)."

    report["transcribed_words"] = len(final_words)
    report["first_word_sec"] = round(first_start, 2)
    report["last_word_sec"] = round(last_end, 2)

    print(
        f"[QA SCANNER] PASSED | {duration:.1f}s | Laplacian={report['avg_laplacian']} | "
        f"Motion={report['avg_motion']} | Audio={mean_db}dB | Words={len(final_words)}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    """ينتج فيديو واحداً كاملاً، يمرره عبر السكانار، ويحفظه في Ready_To_Publish فقط إذا اجتاز الجودة."""
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing Shorts Candidate #{run_idx} ===")

        # 1. توليد القصة واللقطات المتغيرة السرعة
        episode = brain.generate_episode()
        beats = episode["narration_beats"]
        voice_id = episode.get("voice_id", "en-US-AndrewNeural")

        # 2. توليد الجمل الصوتية المتصلة وحذف الصمت الزائد
        beat_wavs = []
        beat_durations = []
        for b_idx, beat in enumerate(beats):
            wav_p = os.path.join(work_dir, f"beat_{b_idx:02d}.wav")
            wav_p, b_dur = media.generate_audio_beat(beat["text"], wav_p, voice_id=voice_id)
            beat_wavs.append(wav_p)
            beat_durations.append(b_dur)
            print(f"[Audio] Beat {b_idx + 1}/{len(beats)} ({beat.get('pace', 'normal')}): {b_dur:.2f}s")

        # 3. دمج ومعايرة الصوت النهائي + تخطيط مدد الـ 18-21 لقطة
        voice_master, final_audio, total_audio_dur = _build_master_audio(beat_wavs, work_dir)
        shot_plan = _compute_shot_durations(beats, beat_durations, total_audio_dur)
        print(f"[Editor] Master audio: {total_audio_dur:.2f}s | Visual shots planned: {len(shot_plan)}")

        # 4. توليد الصور (مع فحص Laplacian + Groq Vision) وتحريك كل لقطة
        shot_clips = []
        for s_idx, shot_cfg in enumerate(shot_plan):
            print(
                f"[Video] Shot {s_idx + 1}/{len(shot_plan)} "
                f"({shot_cfg['duration']:.2f}s | type={shot_cfg['shot_type']} | snap={shot_cfg['snap_zoom']})"
            )
            img_p = os.path.join(work_dir, f"shot_{s_idx:02d}.jpg")
            clip_p = os.path.join(work_dir, f"shot_{s_idx:02d}.mp4")

            media.generate_image(shot_cfg["image_prompt"], img_p)
            build_shot_clip(img_p, clip_p, shot_cfg, s_idx)
            shot_clips.append(clip_p)

        # 5. دمج جميع اللقطات البصرية بدقة إطار كاملة
        concat_txt = os.path.join(work_dir, "shots_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for cp in shot_clips:
                safe_cp = os.path.abspath(cp).replace("\\", "/")
                f.write(f"file '{safe_cp}'\n")

        silent_video = os.path.join(work_dir, "video_silent.mp4")
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", silent_video,
        ], "concat_shots")

        # 6. توليد الترجمة التفاعلية المتزامنة مع الصوت المعاير
        ass_path = os.path.join(work_dir, "captions.ass")
        media.generate_dynamic_ass(voice_master, ass_path)

        # 7. حرق الترجمة ودمج الصوت النهائي لإخراج النسخة المرشحة للفحص
        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        run_cmd([
            "ffmpeg", "-y",
            "-i", silent_video,
            "-i", final_audio,
            "-vf", f"ass='{ass_escaped}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "render_final_candidate")

        # 8. تمرير الفيديو على السكانار الخماسي (QA Scanner)
        passed, qa_result = qa_scan_video(candidate_mp4, ass_path, work_dir)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        # 9. اعتماد الفيديو ونقله إلى طابور النشر + تحديث ذاكرة منع التكرار
        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"paw_{ts}_{_slugify(episode.get('topic_fingerprint', episode['title']))}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        metadata = {
            "filename": f"{base_name}.mp4",
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "title": episode["title"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "format_type": episode.get("format_type", ""),
            "character_id": episode.get("character_id", ""),
            "location": episode.get("location", ""),
            "topic_fingerprint": episode.get("topic_fingerprint", ""),
            "shots_count": len(shot_plan),
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED READY VIDEO: {queued_mp4} | Title: {episode['title']}")
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    # فحص مبكر لتوفير دقائق GitHub Actions المجانية
    if config.PAUSE_PIPELINE:
        print("[Pipeline] PAUSE_PIPELINE is enabled. Exiting cleanly (Fast Early-Exit).")
        sys.exit(0)

    existing = count_queued_videos()
    if existing >= config.MAX_QUEUE_SIZE:
        print(
            f"[Pipeline] Queue already full ({existing}/{config.MAX_QUEUE_SIZE} ready videos). "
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
                print(f"[Pipeline] Candidate #{i} rejected by QA Scanner (attempt {attempt}/2); retrying...")
            except Exception as e:
                print(f"[Pipeline] Candidate #{i} error (attempt {attempt}/2): {e}")

        if not success:
            print(f"[Pipeline] Could not produce a QA-approved video for slot #{i} after 2 attempts.")

    shutil.rmtree(config.WORK_DIR, ignore_errors=True)
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} QA-approved video(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
