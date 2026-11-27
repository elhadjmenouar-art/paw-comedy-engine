import json
import os
import shutil
import subprocess
import config
import brain_and_research as brain
import media_engine as media


def run_ffmpeg(cmd: list, step_name: str):
    """يشغّل FFmpeg ويطبع رسالة الخطأ الدقيقة فقط في حال حدوث خلل."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = (res.stderr or "")[-600:]
        raise RuntimeError(f"FFmpeg failed during '{step_name}':\n{err_tail}")


def get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_scene_clip(image_path: str, audio_path: str, out_clip: str, scene_idx: int):
    """يحرك الصورة بحركة خطية ناعمة (Zoom In/Out) بفلتر Lanczos حاد وتزامن صوتي تام."""
    duration = get_audio_duration(audio_path) + 0.12
    frames = max(1, int(duration * config.FPS) + 10)

    if scene_idx % 2 == 0:
        zoom_expr = f"1.0+0.16*(on/{frames})"
    else:
        zoom_expr = f"1.16-0.16*(on/{frames})"

    vf = (
        f"scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=2160:3840,"
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s={config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}:fps={config.FPS},"
        f"format=yuv420p"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", image_path,
        "-i", audio_path,
        "-vf", vf,
        "-af", "apad",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", str(config.FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{duration:.3f}",
        out_clip
    ]
    run_ffmpeg(cmd, f"build_scene_{scene_idx}")


def qa_verify_video(video_path: str) -> bool:
    """المراقب الذكي: يفحص الأبعاد، الصوت، والمدة عبر FFprobe قبل اعتماد الفيديو."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 100_000:
        print("[QA] FAILED: File missing or too small.")
        return False

    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-show_entries", "stream=codec_type,width,height",
        "-of", "json", video_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)

    duration = float(info["format"]["duration"])
    streams = info.get("streams", [])
    has_video = any(
        s.get("codec_type") == "video"
        and s.get("width") == config.VIDEO_WIDTH
        and s.get("height") == config.VIDEO_HEIGHT
        for s in streams
    )
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if not (has_video and has_audio):
        print(f"[QA] FAILED: Stream mismatch (video={has_video}, audio={has_audio}).")
        return False
    if not (config.MIN_DURATION <= duration <= config.MAX_DURATION):
        print(f"[QA] FAILED: Duration {duration:.1f}s outside Shorts safe range.")
        return False

    print(f"[QA] PASSED! 1080x1920 | Audio OK | Duration: {duration:.1f}s")
    return True


def produce_single_video(index: int):
    work_dir = os.path.join(config.OUTPUT_DIR, f"video_{index}")
    os.makedirs(work_dir, exist_ok=True)
    print(f"\n=== Producing Video #{index} ===")

    try:
        # 1. توليد القصة والـ SEO
        episode = brain.generate_episode(index)
        scenes = episode["scenes"]

        # 2. توليد الصور والصوت والمقاطع لكل مشهد
        clip_paths = []
        for i, sc in enumerate(scenes):
            print(f"[Video {index}] Scene {i + 1}/{len(scenes)}...")
            img_p = os.path.join(work_dir, f"img_{i}.jpg")
            aud_p = os.path.join(work_dir, f"aud_{i}.mp3")
            clip_p = os.path.join(work_dir, f"clip_{i}.mp4")

            media.generate_image(sc["image_prompt"], img_p)
            media.generate_audio(sc["narration"], aud_p)
            build_scene_clip(img_p, aud_p, clip_p, i)
            clip_paths.append(clip_p)

        # 3. دمج المشاهد بسلاسة
        concat_list = os.path.join(work_dir, "concat.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for cp in clip_paths:
                safe_cp = os.path.abspath(cp).replace("\\", "/")
                f.write(f"file '{safe_cp}'\n")

        raw_video = os.path.join(work_dir, "raw_merged.mp4")
        run_ffmpeg([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
            "-c", "copy", raw_video
        ], f"concat_video_{index}")

        # 4. استخراج الصوت الكامل وتوليد الترجمة التفاعلية
        full_audio = os.path.join(work_dir, "full_audio.wav")
        run_ffmpeg([
            "ffmpeg", "-y", "-i", raw_video, "-vn",
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", full_audio
        ], f"extract_audio_{index}")

        ass_path = os.path.join(work_dir, "captions.ass")
        media.generate_dynamic_ass(full_audio, ass_path)

        # 5. حرق الترجمة وإخراج الفيديو النهائي
        final_video = os.path.join(config.OUTPUT_DIR, f"short_{index}.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        run_ffmpeg([
            "ffmpeg", "-y", "-i", raw_video,
            "-vf", f"ass='{ass_escaped}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "copy", final_video
        ], f"burn_captions_{index}")

        # 6. فحص الجودة الصارم (QA)
        if not qa_verify_video(final_video):
            if os.path.exists(final_video):
                os.remove(final_video)
            raise RuntimeError(f"Video #{index} failed QA check and was blocked.")

        # 7. حفظ ملف البيانات (العنوان، الوصف، الهاشتاغات، والتعليق الأول)
        meta_path = os.path.join(config.OUTPUT_DIR, f"short_{index}_seo.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "title": episode["title"],
                "description": episode["description"],
                "pinned_comment": episode["pinned_comment"]
            }, f, indent=2, ensure_ascii=False)

        print(f"[Video {index}] Ready: {final_video} | Title: {episode['title']}")
    finally:
        # تنظيف الملفات المؤقتة دائماً حتى في حال الفشل
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    succeeded = 0
    for idx in range(1, config.VIDEOS_PER_RUN + 1):
        try:
            produce_single_video(idx)
            succeeded += 1
        except Exception as e:
            print(f"[Pipeline] Video #{idx} failed: {e}")

    print(f"\n=== Pipeline Summary: {succeeded}/{config.VIDEOS_PER_RUN} videos produced ===")
    if succeeded == 0:
        raise RuntimeError("No videos were produced successfully.")
