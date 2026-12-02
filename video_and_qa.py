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
    return slug[:36] or "animal_behavior"


def _check_captions_in_first_3s(ass_path: str) -> bool:
    if not os.path.exists(ass_path):
        return False
    pattern = re.compile(r"^Dialogue:\s*1,(\d+):(\d+):(\d+)\.(\d+),")
    with open(ass_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line)
            if m:
                h, mn, sec, cs = map(int, m.groups())
                if (h * 3600 + mn * 60 + sec + cs / 100.0) <= 3.0:
                    return True
    return False


def _opencv_visual_scan(video_path: str, duration: float) -> tuple:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open rendered video.", None

    try:
        sample_count = 16
        step = max(0.3, (duration - 0.5) / sample_count)
        laps, motions = [], []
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
            return False, f"Low sharpness (Laplacian={avg_lap:.1f} < {config.MIN_VIDEO_LAPLACIAN}).", None
        if avg_motion < config.MIN_FINAL_MOTION:
            return False, f"Too static/boring (motion={avg_motion:.2f} < {config.MIN_FINAL_MOTION}).", None

        fracs = [0.08, 0.24, 0.42, 0.58, 0.76, 0.90]
        thumbs = []
        for frac in fracs:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.2, duration * frac) * 1000.0)
            ok, fr = cap.read()
            if ok and fr is not None:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                thumbs.append(Image.fromarray(rgb).resize((240, 426), Image.Resampling.LANCZOS))

        grid_bytes = None
        if len(thumbs) == 6:
            sheet = Image.new("RGB", (720, 852), (12, 12, 12))
            for idx, im in enumerate(thumbs):
                sheet.paste(im, ((idx % 3) * 240, (idx // 3) * 426))
            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=76)
            grid_bytes = buf.getvalue()

        return True, {"avg_laplacian": round(avg_lap, 1), "avg_motion": round(avg_motion, 2)}, grid_bytes
    finally:
        cap.release()


def qa_scan_video(video_path: str, ass_path: str, words: list, episode: dict) -> tuple:
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 350_000:
        return False, "Rendered file missing or too small (<350 KB)."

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
        return False, f"Duration {duration:.1f}s outside benchmark ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

    v_dur = float(v_stream.get("duration") or duration)
    a_dur = float(a_stream.get("duration") or duration)
    if abs(v_dur - a_dur) > 0.65:
        return False, f"A/V sync mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
    report["duration_sec"] = round(duration, 2)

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
    if mean_db < -26.0 or max_db < -8.0:
        return False, f"Audio too quiet (mean={mean_db}dB, max={max_db}dB)."
    report["mean_volume_db"] = mean_db

    bf_res = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-vf", f"blackdetect=d=0.30:pix_th=0.08,freezedetect=n=0.002:d={config.MAX_FREEZE_SEC}",
        "-an", "-f", "null", "-",
    ], "qa_black_freeze", check=False)
    stderr_bf = bf_res.stderr or ""
    black_durs = [float(x) for x in re.findall(r"black_duration:([0-9.]+)", stderr_bf)]
    black_ratio = sum(black_durs) / max(1.0, duration)
    if black_ratio > config.MAX_BLACK_RATIO:
        return False, f"Excessive black frames ({black_ratio:.1%})."

    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", stderr_bf)]
    if freeze_durs and max(freeze_durs) > config.MAX_FREEZE_SEC:
        return False, f"Frozen video detected for {max(freeze_durs):.2f}s."
    report["black_ratio"] = round(black_ratio, 4)

    if not _check_captions_in_first_3s(ass_path):
        return False, "No active captions found in first 3 seconds."

    wps = len(words) / max(1.0, duration)
    pacing = config.BENCHMARK.get("pacing_targets", {})
    min_wps = float(pacing.get("ideal_words_per_sec_min", 2.0))
    if wps < min_wps - 0.35:
        return False, f"Pacing too slow ({wps:.2f} words/sec < benchmark)."

    first_start = words[0][1]
    last_end = words[-1][2]
    if first_start > 2.2:
        return False, f"Narration starts too late ({first_start:.2f}s)."
    if duration - last_end > 2.6:
        return False, f"Long silent tail at end ({duration - last_end:.1f}s)."

    report["transcribed_words"] = len(words)
    report["words_per_sec"] = round(wps, 2)

    cv_ok, cv_data, grid_bytes = _opencv_visual_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    if grid_bytes:
        vis_ok, vis_info = media.verify_final_contact_sheet(grid_bytes, episode)
        if not vis_ok:
            return False, str(vis_info)
        report.update(vis_info)

    print(
        f"[QA SCANNER BENCHMARK] PASSED | Mode={episode['mode']} | {duration:.1f}s | "
        f"WPS={report['words_per_sec']} | Motion={report['avg_motion']} | "
        f"Audio={mean_db}dB | Vision={report.get('vision_final_score', 'ok')}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing Viral Mode-5 Animal Behavior Short Candidate #{run_idx} ===")

        episode = brain.create_audited_episode(work_dir)

        audio_master, audio_whisper, beat_timings, total_dur, tts_engine, bgm_credit = media.build_beat_synced_audio(
            beats=episode["beats"],
            mode=episode["mode"],
            work_dir=work_dir,
        )
        print(f"[Audio] Mastered {total_dur:.2f}s via '{tts_engine}' + ducked BGM across {len(beat_timings)} beats.")

        # إضافة توثيق الموسيقى CC BY 4.0 تلقائياً في وصف الفيديو لضمان أمان تحقيق الدخل
        if bgm_credit and bgm_credit not in episode["description"]:
            episode["description"] = f"{episode['description']}\n\n{bgm_credit}"

        if not (config.MIN_DURATION <= total_dur <= config.MAX_DURATION):
            print(f"[Benchmark Gate] Duration {total_dur:.1f}s outside target ({config.MIN_DURATION}-{config.MAX_DURATION}s).")
            return False

        full_script_text = " ".join(str(b.get("spoken_line") or "").strip() for b in episode["beats"])
        ass_path = os.path.join(work_dir, "captions.ass")
        words = media.generate_dynamic_ass(audio_whisper, ass_path, script_text=full_script_text)

        # مزامنة نقاط القطع مباشرة مع أول كلمة لكل جملة من Whisper
        beat_timings = media.sync_beat_timings_to_whisper(episode["beats"], beat_timings, words, total_dur)

        visual_track_mp4, track_stats = media.render_smart_vertical_video(
            episode=episode,
            beat_timings=beat_timings,
            total_dur=total_dur,
            work_dir=work_dir,
        )

        # طبقة تظليل سفلية ثابتة + طبقة عنوان هوك حديثة تظهر أول 3.2 ثوانٍ فقط ثم تتلاشى
        grad_png = os.path.join(work_dir, "bottom_grad.png")
        hook_png = os.path.join(work_dir, "viral_hook.png")
        media.render_bottom_gradient_png(grad_png)
        media.render_viral_hook_png(hook_png, episode["hook_banner"], episode.get("hook_style", "curiosity"))

        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        fc_final = (
            f"[2:v]format=rgba,fade=t=in:st=0.0:d=0.18:alpha=1,fade=t=out:st=3.0:d=0.35:alpha=1[hook_anim];"
            f"[0:v][1:v]overlay=0:0:shortest=1:format=auto[with_grad];"
            f"[with_grad][hook_anim]overlay=0:0:shortest=1:enable='lte(t,3.45)':format=auto[with_hook];"
            f"color=c=0xFFD000:s={config.VIDEO_WIDTH}x10:r={config.FPS}:d={total_dur:.3f}[bar];"
            f"[with_hook][bar]overlay=x='-W+W*t/{total_dur:.3f}':y={config.VIDEO_HEIGHT - 10}:shortest=1[with_bar];"
            f"[with_bar]ass='{ass_escaped}',format=yuv420p,setsar=1[vout]"
        )

        run_cmd([
            "ffmpeg", "-y",
            "-i", visual_track_mp4,
            "-loop", "1", "-r", str(config.FPS), "-i", grad_png,
            "-loop", "1", "-r", str(config.FPS), "-i", hook_png,
            "-i", audio_master,
            "-filter_complex", fc_final,
            "-map", "[vout]", "-map", "3:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "render_final_animal_short")

        passed, qa_result = qa_scan_video(candidate_mp4, ass_path, words, episode)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"behavior_{ts}_{_slugify(episode.get('topic_fingerprint', episode['title']))}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        metadata = {
            "filename": f"{base_name}.mp4",
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "mode": episode["mode"],
            "tts_engine": tts_engine,
            "bgm_credit": bgm_credit,
            "title": episode["title"],
            "hook_banner": episode["hook_banner"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "source_video_id": episode["source_video_id"],
            "source_url": episode["source_url"],
            "source_channel": episode["source_channel"],
            "source_license": episode["source_license"],
            "clip_start": 0.0,
            "clip_end": total_dur,
            "topic_fingerprint": episode["topic_fingerprint"],
            "brain_qa_score": episode.get("brain_qa_score"),
            "face_track_stats": track_stats,
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED VIRAL MODE-5 SHORT: {queued_mp4} | Hook={episode['hook_banner']}")
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    if config.PAUSE_PIPELINE:
        print("[Pipeline] PAUSE_PIPELINE is enabled. Fast Early-Exit.")
        sys.exit(0)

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
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} Viral Mode-5 Short(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
