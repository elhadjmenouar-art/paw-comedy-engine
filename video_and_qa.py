import datetime
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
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
    return slug[:36] or "comedy_short"


def _check_captions_in_first_5s(ass_path: str) -> bool:
    if not os.path.exists(ass_path):
        return False
    pattern = re.compile(r"^Dialogue:\s*1,(\d+):(\d+):(\d+)\.(\d+),")
    with open(ass_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line)
            if m:
                h, mn, sec, cs = map(int, m.groups())
                start_sec = h * 3600 + mn * 60 + sec + cs / 100.0
                if start_sec <= 5.5:
                    return True
    return False


def _opencv_visual_scan(video_path: str, duration: float) -> tuple:
    """الطبقة الرابعة من السكانار: فحص الحدة والحركة وخلو الإطارات من السواد وتكوين شبكة 6 لقطات."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open rendered video.", None

    try:
        sample_count = 16
        step = max(0.3, (duration - 0.5) / sample_count)
        laps = []
        motions = []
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

        if len(laps) < 6:
            return False, "Too few readable frames during OpenCV scan.", None

        avg_lap = float(np.mean(laps))
        avg_motion = float(np.mean(motions)) if motions else 0.0

        if avg_lap < config.MIN_VIDEO_LAPLACIAN:
            return False, f"Low visual sharpness (Laplacian={avg_lap:.1f} < {config.MIN_VIDEO_LAPLACIAN}).", None
        if avg_motion < config.MIN_FINAL_MOTION:
            return False, f"Static/frozen video detected (motion={avg_motion:.2f} < {config.MIN_FINAL_MOTION}).", None

        # التقاط 6 لقطات موزعة لتكوين شبكة 3x2 لفحص Groq Vision النهائي
        fracs = [0.08, 0.24, 0.42, 0.58, 0.76, 0.91]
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

        return True, {"avg_laplacian": round(avg_lap, 1), "avg_motion": round(avg_motion, 2)}, grid_bytes
    finally:
        cap.release()


def qa_scan_video(video_path: str, ass_path: str, words: list, episode: dict) -> tuple:
    """السكانار الشامل (6 طبقات) لفحص الفيديوهات الكوميدية الواقعية قبل دخول الطابور."""
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 350_000:
        return False, "Rendered file missing or too small (<350 KB)."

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
        return False, f"Duration {duration:.1f}s outside optimal Shorts range ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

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
    if mean_db < -32.0 or max_db < -10.0:
        return False, f"Audio too quiet (mean={mean_db}dB, max={max_db}dB)."
    report["mean_volume_db"] = mean_db

    # 3. كشف الشاشات السوداء والتجمّد (blackdetect + freezedetect)
    bf_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-vf", f"blackdetect=d=0.35:pix_th=0.08,freezedetect=n=0.002:d={config.MAX_FREEZE_SEC}",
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

    # 4. فحص OpenCV للحدة والحركة وتكوين شبكة المراجعة
    cv_ok, cv_data, grid_bytes = _opencv_visual_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    # 5. التحقق من الترجمة التفاعلية والكلام الحقيقي (مع السماح بضحك الجمهور في النهاية)
    if not _check_captions_in_first_5s(ass_path):
        return False, "No active captions found in the first 5.5 seconds."
    if len(words) < 18:
        return False, f"Too few transcribed words ({len(words)})."

    first_start = words[0][1]
    last_end = words[-1][2]
    if first_start > 5.0:
        return False, f"Speech starts too late ({first_start:.2f}s > 5.0s)."
    if duration - last_end > 6.5:
        return False, f"Long non-speech tail at end ({duration - last_end:.1f}s)."

    report["transcribed_words"] = len(words)
    report["first_word_sec"] = round(first_start, 2)
    report["last_word_sec"] = round(last_end, 2)

    # 6. المراجعة البصرية النهائية عبر Groq Vision
    if grid_bytes:
        vis_ok, vis_info = media.verify_final_contact_sheet(grid_bytes, episode)
        if not vis_ok:
            return False, str(vis_info)
        report.update(vis_info)

    print(
        f"[QA SCANNER 6/6] PASSED | {duration:.1f}s | Lap={report['avg_laplacian']} | "
        f"Motion={report['avg_motion']} | Audio={mean_db}dB | Words={len(words)} | "
        f"Vision={report.get('vision_final_score', 'ok')}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing Auto-Clipped Real Comedy Short Candidate #{run_idx} ===")

        # 1. البحث في Creative Commons وتفريغ الصوت بـ Whisper واختيار أضحك لقطة معتمدة
        episode = brain.discover_and_select_comedy_clip(work_dir)

        # 2. تحميل الجزء المختار فقط بدقة HD عبر طبقات فك الحظر (WARP + PO Token)
        raw_clip, needs_trim = media.download_comedy_clip_segment(episode, work_dir)

        # 3. توحيد الإطارات (30fps) واستخراج الصوت البشري الحقيقي موحداً على -14 LUFS
        norm_30fps, audio_master, audio_whisper, actual_dur = media.prepare_clean_clip_and_audio(
            raw_video_path=raw_clip,
            needs_local_trim=needs_trim,
            clip_start=float(episode["clip_start"]),
            clip_duration=float(episode["clip_duration"]),
            work_dir=work_dir,
        )

        # 4. توليد الترجمة المتزامنة كلمة بكلمة عبر Faster-Whisper
        ass_path = os.path.join(work_dir, "captions.ass")
        words = media.generate_dynamic_ass(audio_whisper, ass_path)

        # 5. تتبع الوجه الذكي والتحويل العمودي 1080x1920 + تقريب خاطف عند النكتة
        reframed_mp4 = os.path.join(work_dir, "reframed_vertical.mp4")
        ft_stats = media.reframe_video_face_track(
            src_30fps_mp4=norm_30fps,
            out_vertical_mp4=reframed_mp4,
            punchline_rel_sec=float(episode.get("punchline_rel_sec", actual_dur * 0.72)),
            work_dir=work_dir,
        )

        # 6. رسم طبقة الهوك العلوي وشارة إسناد الرخصة (CC BY)
        ui_png = os.path.join(work_dir, "top_hook_ui.png")
        media.render_top_hook_and_credit_png(
            out_png=ui_png,
            hook_banner=episode["hook_banner"],
            source_channel=episode["source_channel"],
        )

        # 7. الريندر النهائي الاحترافي (مع تظليل خفيف لأسفل الشاشة لوضوح الترجمة وشريط التقدم)
        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        fc_final = (
            f"color=c=0x00E5FF:s={config.VIDEO_WIDTH}x10:r={config.FPS}:d={actual_dur:.3f}[bar];"
            f"[0:v]drawbox=x=0:y={config.VIDEO_HEIGHT - 560}:w={config.VIDEO_WIDTH}:h=560:color=black@0.26:t=fill[shaded];"
            f"[shaded][1:v]overlay=0:0:shortest=1:format=auto[with_ui];"
            f"[with_ui][bar]overlay=x='-W+W*t/{actual_dur:.3f}':y={config.VIDEO_HEIGHT - 10}:shortest=1[with_bar];"
            f"[with_bar]ass='{ass_escaped}',format=yuv420p,setsar=1[vout]"
        )

        run_cmd([
            "ffmpeg", "-y",
            "-i", reframed_mp4,
            "-loop", "1", "-r", str(config.FPS), "-i", ui_png,
            "-i", audio_master,
            "-filter_complex", fc_final,
            "-map", "[vout]", "-map", "2:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "render_final_comedy_short")

        # 8. تمرير الفيديو النهائي عبر السكانار السداسي الشامل
        passed, qa_result = qa_scan_video(candidate_mp4, ass_path, words, episode)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        # 9. اعتماد الفيديو ونقله إلى Ready_To_Publish وتسجيل التاريخ
        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"comedy_{ts}_{_slugify(episode.get('topic_fingerprint', episode['title']))}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        metadata = {
            "filename": f"{base_name}.mp4",
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "title": episode["title"],
            "hook_banner": episode["hook_banner"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "source_video_id": episode["source_video_id"],
            "source_url": episode["source_url"],
            "source_channel": episode["source_channel"],
            "source_license": episode["source_license"],
            "clip_start": episode["clip_start"],
            "clip_end": episode["clip_end"],
            "topic_fingerprint": episode["topic_fingerprint"],
            "brain_qa_score": episode.get("brain_qa_score"),
            "face_track_stats": ft_stats,
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED READY REAL COMEDY SHORT: {queued_mp4} | Title: {episode['title']}")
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
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} QA-approved Real Comedy Short(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
