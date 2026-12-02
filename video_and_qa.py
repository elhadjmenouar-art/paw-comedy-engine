import datetime
import glob
import json
import os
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
    return slug[:36] or "optical_illusion"


def _check_captions_start_early(ass_path: str) -> bool:
    if not os.path.exists(ass_path):
        return False
    pattern = re.compile(r"^Dialogue:\s*1,(\d+):(\d+):(\d+)\.(\d+),")
    with open(ass_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line)
            if m:
                h, mn, sec, cs = map(int, m.groups())
                if (h * 3600 + mn * 60 + sec + cs / 100.0) <= 2.2:
                    return True
    return False


def _opencv_final_illusion_scan(video_path: str, duration: float) -> tuple:
    """
    بوابة الفحص البصري النهائي للفيديو المدمج:
    تتحقق من أن الخدعة واضحة ومتوهجة في مركز الشاشة وأن الحركة مستمرة ولا توجد إطارات مكسورة.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open rendered video."

    try:
        sample_count = 14
        step = max(0.3, (duration - 0.6) / sample_count)
        center_means, center_motions, header_means = [], [], []
        prev_gray = None

        for i in range(sample_count):
            t_sec = min(duration - 0.2, 0.3 + i * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # فحص منطقة العنوان العلوي
            top_roi = cv2.cvtColor(frame[140:420, 120:960], cv2.COLOR_BGR2GRAY)
            header_means.append(float(np.mean(top_roi)))

            # فحص منطقة الخدعة المركزية
            mid_roi = cv2.resize(frame[500:1340, 120:960], (210, 210), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(mid_roi, cv2.COLOR_BGR2GRAY)
            center_means.append(float(np.mean(gray)))

            if prev_gray is not None:
                center_motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray

        if len(center_means) < 8:
            return False, "Too few readable frames during final OpenCV scan."

        avg_center_b = float(np.mean(center_means))
        avg_center_m = float(np.mean(center_motions)) if center_motions else 0.0
        avg_header_b = float(np.mean(header_means)) if header_means else 0.0

        if avg_header_b < 2.0:
            return False, f"Top headline appears missing/blank (header_b={avg_header_b:.2f})."
        if avg_center_b < config.MIN_ROI_BRIGHTNESS:
            return False, f"Center illusion too dim/blank (brightness={avg_center_b:.2f})."
        if avg_center_m < config.MIN_ROI_MOTION:
            return False, f"Center illusion appears static/frozen (motion={avg_center_m:.2f})."

        return True, {
            "final_center_brightness": round(avg_center_b, 2),
            "final_center_motion": round(avg_center_m, 2),
            "final_header_brightness": round(avg_header_b, 2),
        }
    finally:
        cap.release()


def qa_scan_final_video(
    video_path: str,
    ass_path: str,
    words: list,
    max_line_px: int,
    episode: dict,
) -> tuple:
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 300_000:
        return False, "Final MP4 missing or unexpectedly small (<300 KB)."

    probe = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-show_entries", "stream=codec_type,width,height,duration,avg_frame_rate",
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
        return False, f"Duration {duration:.2f}s outside spec ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

    v_dur = float(v_stream.get("duration") or duration)
    a_dur = float(a_stream.get("duration") or duration)
    if abs(v_dur - a_dur) > 0.45:
        return False, f"A/V sync mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
    report["duration_sec"] = round(duration, 2)

    # فحص مستوى الصوت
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
    if mean_db < -24.0 or max_db < -7.0:
        return False, f"Audio too quiet (mean={mean_db}dB, max={max_db}dB)."
    report["mean_volume_db"] = mean_db

    # فحص عدم تجمد الفيديو
    frz_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-vf", f"freezedetect=n=0.001:d={config.MAX_FREEZE_SEC}",
        "-an", "-f", "null", "-",
    ], "qa_freeze", check=False)
    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", frz_res.stderr or "")]
    if freeze_durs and max(freeze_durs) > config.MAX_FREEZE_SEC:
        return False, f"Frozen video detected ({max(freeze_durs):.2f}s)."

    # فحص الترجمة والتوقيت وعرض السطر بالبكسل
    if max_line_px > config.MAX_CAPTION_WIDTH_PX:
        return False, f"Caption line too wide ({max_line_px}px > {config.MAX_CAPTION_WIDTH_PX}px)."
    if not _check_captions_start_early(ass_path):
        return False, "No active captions found in first 2.2 seconds."
    if not words:
        return False, "Whisper produced 0 words."

    wps = len(words) / max(1.0, duration)
    if wps < 1.85:
        return False, f"Narration pacing too slow ({wps:.2f} words/sec)."
    if words[0][1] > 1.8:
        return False, f"Narration starts too late ({words[0][1]:.2f}s)."
    if duration - words[-1][2] > 2.2:
        return False, f"Long silent tail at end ({duration - words[-1][2]:.2f}s)."

    report["transcribed_words"] = len(words)
    report["words_per_sec"] = round(wps, 2)
    report["max_caption_px"] = max_line_px

    # بوابة الفحص البصري النهائي
    cv_ok, cv_data = _opencv_final_illusion_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    print(
        f"[QA SCANNER] PASSED ALL 4 GATES | Engine={episode['illusion_id']} | "
        f"{duration:.1f}s @ {config.FPS}fps | WPS={report['words_per_sec']} | "
        f"CaptionMax={max_line_px}px | Audio={mean_db}dB | Motion={report['final_center_motion']}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing 60FPS Kinetic Illusion Short Candidate #{run_idx} ===")

        # Gate 1: العقل الذكي + فحص السكربت وأمان تحقيق الدخل
        episode = brain.create_audited_episode()

        # توليد الصوت المتصل الواحد + الخلفية الإلكترونية المنوّمة
        audio_master, audio_whisper, total_dur, tts_engine = media.build_continuous_studio_audio(
            narration=episode["narration"],
            work_dir=work_dir,
            seed=episode["seed"],
        )
        print(f"[Audio] Continuous {total_dur:.2f}s mastered via '{tts_engine}' + hypnotic synth.")

        if not (config.MIN_DURATION <= total_dur <= config.MAX_DURATION):
            print(f"[Gate 2] Duration {total_dur:.2f}s outside target ({config.MIN_DURATION}-{config.MAX_DURATION}s).")
            return False

        # Gate 2: توليد الترجمة المقاسة بالبكسل الفعلي
        ass_path = os.path.join(work_dir, "captions.ass")
        words, max_line_px = media.generate_safe_kinetic_ass(
            audio_whisper_wav=audio_whisper,
            ass_path=ass_path,
            script_text=episode["narration"],
            accent_rgb=episode["palette"]["accent_rgb"],
        )
        if max_line_px > config.MAX_CAPTION_WIDTH_PX:
            print(f"[Gate 2] Blocked: caption width {max_line_px}px exceeded safe bound.")
            return False

        # Gate 3: تصيير الخدعة الحركية ثلاثية الأبعاد بدقة 60 FPS + Bloom
        visual_mp4 = os.path.join(work_dir, "visual_60fps.mp4")
        render_stats = media.render_kinetic_illusion_video(
            episode=episode,
            total_dur=total_dur,
            out_mp4=visual_mp4,
        )
        if render_stats["avg_roi_brightness"] < config.MIN_ROI_BRIGHTNESS:
            print(f"[Gate 3] Blocked: rendered illusion brightness too low ({render_stats['avg_roi_brightness']}).")
            return False
        if render_stats["avg_roi_motion"] < config.MIN_ROI_MOTION:
            print(f"[Gate 3] Blocked: rendered illusion motion too low ({render_stats['avg_roi_motion']}).")
            return False

        # دمج نهائي نظيف (حرق الترجمة + دمج الصوت في تمريرة واحدة سريعة)
        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        run_cmd([
            "ffmpeg", "-y",
            "-i", visual_mp4,
            "-i", audio_master,
            "-vf", f"ass='{ass_escaped}',format=yuv420p,setsar=1",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(config.FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "mux_final_illusion_short")

        # Gate 4: الفحص النهائي الشامل قبل السماح بدخول الطابور
        passed, qa_result = qa_scan_final_video(candidate_mp4, ass_path, words, max_line_px, episode)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"illusion_{ts}_{_slugify(episode['illusion_id'])}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        metadata = {
            "filename": f"{base_name}.mp4",
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "mode": episode["mode"],
            "illusion_id": episode["illusion_id"],
            "palette_id": episode["palette_id"],
            "tts_engine": tts_engine,
            "title": episode["title"],
            "hook_banner": episode["top_headline"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "source_platform": "procedural_3d_engine",
            "source_license": "100% Original Procedural Visuals & Synthesized Audio",
            "clip_start": 0.0,
            "clip_end": total_dur,
            "topic_fingerprint": episode["topic_fingerprint"],
            "brain_qa_score": episode.get("brain_qa_score"),
            "render_stats": render_stats,
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED 60FPS ILLUSION SHORT: {queued_mp4} | Title='{episode['title']}'")
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    if config.PAUSE_PIPELINE:
        print("[Pipeline] PAUSE_PIPELINE is enabled. Fast Early-Exit.")
        sys.exit(0)

    media.preflight_check()

    existing = count_queued_videos()
    if existing >= config.MAX_QUEUE_SIZE:
        print(f"[Pipeline] Queue full ({existing}/{config.MAX_QUEUE_SIZE}). Fast Early-Exit.")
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
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} 60FPS Kinetic Illusion Short(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
