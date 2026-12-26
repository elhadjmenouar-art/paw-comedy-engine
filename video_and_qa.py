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
import niche_guard
import notifier
import state_store
import thumbnail_gen

# محركات مستقرّة 100% ومجربة تُستخدم كشبكة أمان مضمونة في المحاولة الثالثة فقط عند الحاجة
_ROCK_SOLID_FALLBACKS = {
    "harmonic_hex_prism",
    "harmonic_dna_ribbon",
    "quantum_bounce_chamber",
    "orbital_constellation_web",
}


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
    return slug[:36] or "physics_sim"


def _check_mp4_ftyp_signature(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 400_000:
        return False
    with open(video_path, "rb") as f:
        head = f.read(32)
    return len(head) >= 12 and b"ftyp" in head


def _opencv_final_scan(video_path: str, duration: float) -> tuple:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open final rendered video."

    try:
        sample_count = 16
        step = max(0.4, (duration - 1.0) / sample_count)
        center_means, center_motions, header_means = [], [], []
        prev_gray = None

        for i in range(sample_count):
            t_sec = min(duration - 0.3, 0.4 + i * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            top_roi = cv2.cvtColor(frame[155:390, 60:1020], cv2.COLOR_BGR2GRAY)
            header_means.append(float(np.mean(top_roi)))

            mid_roi = cv2.resize(frame[450:1430, 80:1000], (200, 220), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(mid_roi, cv2.COLOR_BGR2GRAY)
            center_means.append(float(np.mean(gray)))

            if prev_gray is not None:
                center_motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray

        if len(center_means) < 10:
            return False, "Too few readable frames during final OpenCV scan."

        avg_header = float(np.mean(header_means))
        avg_center_b = float(np.mean(center_means))
        avg_center_m = float(np.mean(center_motions)) if center_motions else 0.0

        if avg_header < 1.8:
            return False, f"Top hook header missing/blank (header_b={avg_header:.2f})."
        if avg_center_b < config.MIN_ROI_BRIGHTNESS:
            return False, f"Simulation area too dim/blank (brightness={avg_center_b:.2f})."
        if avg_center_m < config.MIN_ROI_MOTION:
            return False, f"Simulation appears static/frozen (motion={avg_center_m:.2f})."

        return True, {
            "final_header_brightness": round(avg_header, 2),
            "final_center_brightness": round(avg_center_b, 2),
            "final_center_motion": round(avg_center_m, 2),
        }
    finally:
        cap.release()


def qa_scan_final_video(video_path: str, episode: dict, render_stats: dict) -> tuple:
    report = {}

    if not _check_mp4_ftyp_signature(video_path):
        return False, "Final MP4 missing, too small (<400 KB), or failed ftyp binary header check."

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
    if abs(v_dur - a_dur) > 0.35:
        return False, f"A/V sync mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
    report["duration_sec"] = round(duration, 2)
    report["ftyp_ok"] = True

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
    if mean_db < -28.0 or max_db < -8.0:
        return False, f"Audio too quiet (mean={mean_db}dB, max={max_db}dB)."
    report["mean_volume_db"] = mean_db
    report["max_volume_db"] = max_db

    if int(render_stats.get("audio_events", 0)) < 20:
        return False, f"Too few synthesized musical events ({render_stats.get('audio_events')})."

    cv_ok, cv_data = _opencv_final_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    print(
        f"[Scanner Gate 4] PASSED ALL 4 GATES | Engine={episode['engine_id']} ({episode.get('variant')}) | "
        f"{duration:.1f}s @ {config.FPS}fps | Notes={render_stats['audio_events']} | "
        f"Audio={mean_db}dB | Motion={report['final_center_motion']} | ftyp=OK"
    )
    return True, report


def produce_and_queue_video(run_idx: int, exclude_engine_ids: set) -> tuple:
    """
    يُرجع دائماً (success: bool, chosen_engine_id: str, reason: str)
    حتى عند وقوع أي خطأ داخلي، لضمان استبعاد المحرك المتعثر فوراً في المحاولة التالية.
    """
    work_dir = os.path.join(config.WORK_DIR, f"sim_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    chosen_engine_id = ""
    try:
        print(f"\n=== Producing CortexLab v2.1 60FPS Scientific Short #{run_idx} ===")

        episode = brain.create_audited_episode(exclude_engine_ids=exclude_engine_ids)
        chosen_engine_id = str(episode.get("engine_id") or "")

        visual_mp4, audio_wav, total_dur, render_stats = media.build_simulation_video_and_audio(
            episode=episode,
            work_dir=work_dir,
        )

        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        run_cmd([
            "ffmpeg", "-y",
            "-i", visual_mp4,
            "-i", audio_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "mux_final_simulation")

        passed, qa_result = qa_scan_final_video(candidate_mp4, episode, render_stats)
        if not passed:
            print(f"[Scanner Gate 4] BLOCKED VIDEO: {qa_result}")
            return False, chosen_engine_id, str(qa_result)

        niche_ok, niche_reason = niche_guard.validate_episode_niche_lock(
            engine_id=episode["engine_id"],
            title=episode["title"],
            description=episode["description"],
            category_id=config.CHANNEL_CATEGORY_ID,
            tags=episode.get("tags", []),
        )
        if not niche_ok:
            print(f"[Niche Guard] BLOCKED VIDEO: {niche_reason}")
            notifier.send_telegram_alert("Stage 1", "Blocked off-niche candidate", f"{episode['engine_id']}: {niche_reason}")
            return False, chosen_engine_id, f"Niche-lock blocked: {niche_reason}"

        os.makedirs(config.QUEUE_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"sim_{ts}_{_slugify(episode['engine_id'])}"
        queued_mp4 = os.path.join(config.QUEUE_DIR, f"{base_name}.mp4")
        queued_jpg = os.path.join(config.QUEUE_DIR, f"{base_name}.jpg")
        queued_meta = os.path.join(config.QUEUE_DIR, f"{base_name}.json")

        shutil.move(candidate_mp4, queued_mp4)

        thumb_meta = {}
        try:
            series_badge = f"PHYSICS LAB | SIM #{episode.get('series_number') or ''}".strip(" |")
            accent = (episode.get("palette") or {}).get("stops_rgb", [[0, 220, 255]])[1]
            thumb_meta = thumbnail_gen.generate_shorts_thumbnail(
                video_path=queued_mp4,
                out_jpg_path=queued_jpg,
                headline=episode.get("top_hook") or episode["title"],
                badge=series_badge,
                accent_rgb=accent,
            )
        except Exception as tex:
            print(f"[Thumbnail] Warning (non-fatal): {str(tex)[:140]}", flush=True)

        metadata = {
            "filename": f"{base_name}.mp4",
            "thumbnail": f"{base_name}.jpg" if thumb_meta else "",
            "thumbnail_bytes": thumb_meta.get("size_bytes", 0) if thumb_meta else 0,
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "mode": episode["mode"],
            "series_number": episode.get("series_number"),
            "playlist_title": episode.get("playlist_title", ""),
            "ai_source": episode.get("ai_source", "local_fallback"),
            "science_emoji": episode.get("science_emoji", "⚛️"),
            "engine_id": episode["engine_id"],
            "engine_name": episode["engine_name"],
            "science_tag": episode["science_tag"],
            "variant": episode["variant"],
            "combo_key": episode["combo_key"],
            "palette_id": episode["palette_id"],
            "instrument": episode["instrument"],
            "scale_id": episode["scale_id"],
            "is_loop": episode["is_loop"],
            "title": episode["title"],
            "hook_banner": episode["top_hook"],
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "optimal_publish_utc": episode["optimal_publish_utc"],
            "recommended_slots_utc": episode["recommended_slots_utc"],
            "tags": episode.get("tags", []),
            "source_platform": "cortexlab_procedural_engine_v2",
            "source_license": "100% Original Procedural Physics Visuals & Synthesized Audio",
            "clip_start": 0.0,
            "clip_end": total_dur,
            "topic_fingerprint": episode["topic_fingerprint"],
            "brain_qa_score": episode["brain_qa_score"],
            "render_stats": render_stats,
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(
            f"[Queue] SAVED 60FPS LAB SHORT: {queued_mp4} | Thumb={bool(thumb_meta)} | "
            f"Engine='{episode['engine_id']}' ({episode['variant']}) | NextPeak='{episode['optimal_publish_utc']}'"
        )
        return True, chosen_engine_id, f"{base_name}.mp4 | {episode['title']} ({episode.get('ai_source', 'local')})"
    except Exception as e:
        return False, chosen_engine_id, str(e)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    if config.PAUSE_PIPELINE:
        print("[Pipeline] PAUSE_PIPELINE is enabled. Fast Early-Exit.")
        state_store.update_pipeline_status("stage1", {"status": "paused", "produced": 0})
        sys.exit(0)

    media.preflight_check()

    existing = count_queued_videos()
    if existing >= config.MAX_QUEUE_SIZE:
        print(f"[Pipeline] Queue full ({existing}/{config.MAX_QUEUE_SIZE}). Fast Early-Exit.")
        state_store.update_pipeline_status("stage1", {"status": "skipped_queue_full", "queue_count": existing})
        sys.exit(0)

    to_produce = min(config.VIDEOS_PER_RUN, config.MAX_QUEUE_SIZE - existing)
    print(f"[Pipeline] Queue status: {existing}/{config.MAX_QUEUE_SIZE}. Target this run: {to_produce} video(s).")

    all_engine_ids = {str(e.get("id") or "") for e in config.SPEC.get("engines", []) if e.get("id")}
    produced = 0
    details = []
    errors = []

    for i in range(1, to_produce + 1):
        success = False
        failed_engines = set()
        for attempt in range(1, 4):
            exclude_now = set(failed_engines)
            if attempt == 3:
                non_fallback = all_engine_ids - _ROCK_SOLID_FALLBACKS
                if _ROCK_SOLID_FALLBACKS - failed_engines:
                    exclude_now |= non_fallback
                    print("[Pipeline] Attempt 3/3 engaging Zero-Fail fallback pool...")

            ok, eng_id, reason = produce_and_queue_video(i, exclude_engine_ids=exclude_now)
            if ok:
                produced += 1
                success = True
                details.append(reason)
                break

            if eng_id:
                failed_engines.add(eng_id)
            errors.append(f"{eng_id or 'unknown'} (a{attempt}): {str(reason)[:120]}")
            print(
                f"[Pipeline] Candidate #{i} failed on '{eng_id or 'unknown'}' "
                f"(attempt {attempt}/3): {reason} | Switching to fresh engine..."
            )

        if not success:
            print(f"[Pipeline] Could not produce a QA-approved video for slot #{i} after 3 attempts.")

    shutil.rmtree(config.WORK_DIR, ignore_errors=True)
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} CortexLab v2.2 Short(s) queued ===")

    state_store.update_pipeline_status(
        "stage1",
        {
            "status": "ok" if produced > 0 else "failed",
            "produced": produced,
            "target": to_produce,
            "queue_count": count_queued_videos(),
            "details": details[:3],
            "errors": errors[:3],
        },
    )

    if produced == 0:
        notifier.send_telegram_alert(
            "Stage 1",
            "Failed to produce any QA-approved Short",
            " | ".join(errors[:3]) or "Unknown render error",
        )
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
