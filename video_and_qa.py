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
    """يشغّل أوامر FFmpeg/FFprobe ويطبع سبب الخطأ الدقيق عند الفشل."""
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


def _read_wav_stereo_float(path: str) -> tuple:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 1:
        data = np.column_stack([raw, raw])
    else:
        data = raw.reshape(-1, ch)[:, :2]
    return data, sr


def _write_wav_stereo_float(data: np.ndarray, path: str, sr: int = 44100):
    pcm = (np.clip(data, -0.98, 0.98) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _build_master_audio_with_bgm_and_sfx(
    beats: list,
    beat_wavs: list,
    music_mood: str,
    work_dir: str,
) -> tuple:
    """
    يبني مسارين صوتيين بدقة العينة الواحدة:
    1. voice_master.wav (صوت صافٍ لتدقيق Whisper وتوليد الترجمة بدقة 100%).
    2. mixed_master.wav (صوت + مؤثرات صوتية متزامنة مع النقلات + موسيقى كوميدية بخفض تلقائي Auto-Ducking + loudnorm).
    """
    sr = 44100
    gap_samples = int(0.06 * sr)
    tail_samples = int(0.35 * sr)

    beat_arrays = []
    beat_offsets_samples = []
    beat_exact_durs = []
    cursor = 0

    for idx, wav_p in enumerate(beat_wavs):
        arr, file_sr = _read_wav_stereo_float(wav_p)
        if file_sr != sr:
            raise RuntimeError(f"Unexpected sample rate {file_sr} in {wav_p}")
        beat_offsets_samples.append(cursor)
        beat_arrays.append(arr)
        gap = gap_samples if idx < len(beat_wavs) - 1 else tail_samples
        beat_exact_durs.append((len(arr) + gap) / sr)
        cursor += len(arr) + gap

    total_samples = cursor
    voice_buf = np.zeros((total_samples, 2), dtype=np.float32)
    sfx_buf = np.zeros((total_samples, 2), dtype=np.float32)

    for idx, (arr, off) in enumerate(zip(beat_arrays, beat_offsets_samples)):
        voice_buf[off:off + len(arr)] += arr

        # إضافة مؤثر صوتي خفيف ومتوازن عند بداية النقلة الكوميدية
        sfx_name = str(beats[idx].get("sfx", "none")).lower()
        if idx == 0 and sfx_name == "none":
            sfx_name = "pop"
        if sfx_name != "none":
            sfx_mono = media.generate_sfx_array(sfx_name, sr=sr)
            s_off = max(0, off - int(0.03 * sr))
            end = min(total_samples, s_off + len(sfx_mono))
            seg = sfx_mono[:end - s_off] * 0.24
            sfx_buf[s_off:end, 0] += seg
            sfx_buf[s_off:end, 1] += seg

    # حفظ الصوت الصافي لـ Whisper
    voice_raw_wav = os.path.join(work_dir, "voice_raw.wav")
    voice_master = os.path.join(work_dir, "voice_master.wav")
    _write_wav_stereo_float(voice_buf, voice_raw_wav, sr=sr)
    run_cmd([
        "ffmpeg", "-y", "-i", voice_raw_wav,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=10",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        voice_master,
    ], "normalize_voice_master")

    # توليد الموسيقى الكوميدية وتطبيق خفض تلقائي ذكي (Auto-Ducking) تحت الكلام
    total_dur = total_samples / sr
    bgm_mono = media.generate_comedy_bgm_array(total_dur, mood=music_mood, sr=sr)
    if len(bgm_mono) < total_samples:
        bgm_mono = np.pad(bgm_mono, (0, total_samples - len(bgm_mono)))
    else:
        bgm_mono = bgm_mono[:total_samples]

    # غلاف شدة الكلام لخفض الموسيقى بنعومة أثناء النطق ورفعها قليلاً في السكتات القصيرة
    voice_mono_abs = np.mean(np.abs(voice_buf), axis=1)
    win = int(0.18 * sr)
    kernel = np.ones(win, dtype=np.float32) / win
    voice_env = np.convolve(voice_mono_abs, kernel, mode="same")
    speech_mask = np.clip(voice_env / 0.045, 0.0, 1.0)
    bgm_gain = 0.22 - 0.11 * speech_mask  # 0.11 أثناء الكلام، 0.22 أثناء الوقفات
    bgm_ducked = bgm_mono * bgm_gain

    mixed_buf = voice_buf + sfx_buf
    mixed_buf[:, 0] += bgm_ducked
    mixed_buf[:, 1] += bgm_ducked

    peak = float(np.max(np.abs(mixed_buf)))
    if peak > 0.94:
        mixed_buf *= (0.94 / peak)

    mixed_raw_wav = os.path.join(work_dir, "mixed_raw.wav")
    mixed_master = os.path.join(work_dir, "mixed_master.wav")
    _write_wav_stereo_float(mixed_buf, mixed_raw_wav, sr=sr)

    run_cmd([
        "ffmpeg", "-y", "-i", mixed_raw_wav,
        "-af", "loudnorm=I=-15:TP=-1.5:LRA=9",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        mixed_master,
    ], "normalize_mixed_master")

    final_dur = media.get_audio_duration(mixed_master)
    print(f"[Audio] Built live comedy audio ({final_dur:.2f}s | mood={music_mood} | Auto-Ducking + SFX)")
    return voice_master, mixed_master, beat_exact_durs, final_dur


def _compute_shot_plan(beats: list, beat_durs: list, total_audio_dur: float) -> list:
    """يوزّع مدد اللقطات بإيقاع سريع (1.5 إلى 3.2 ثانية لكل لقطة) لتطابق المدة الفعلية للصوت."""
    plan = []
    for beat, b_dur in zip(beats, beat_durs):
        shots = beat["shots"]
        n = len(shots)
        pace = str(beat.get("pace", "normal")).lower()

        if pace == "hook" and n == 2:
            weights = [0.43, 0.57]
        elif pace == "punchline" and n == 2:
            weights = [0.45, 0.55]
        else:
            weights = [1.0 / n] * n

        for idx, sh in enumerate(shots):
            dur = max(1.05, b_dur * weights[idx])
            plan.append({
                "search_queries": sh["search_queries"],
                "visual_expectation": sh.get("visual_expectation", ""),
                "snap_zoom": bool(sh.get("snap_zoom", False)),
                "pace": pace,
                "duration": dur,
            })

    if plan:
        cur_sum = sum(x["duration"] for x in plan)
        diff = total_audio_dur - cur_sum
        if abs(diff) > 0.01:
            if diff > 0:
                plan[-1]["duration"] += diff
            else:
                ratio = total_audio_dur / max(0.1, cur_sum)
                for x in plan:
                    x["duration"] = max(0.95, x["duration"] * ratio)

    return plan


def build_real_video_shot(clip_info: dict, out_clip: str, shot_cfg: dict, shot_idx: int):
    """
    يقصّ أفضل لحظة حركة من الفيديو الحقيقي، يضبط المقاس العمودي 1080x1920 ويوحّد الألوان،
    ويطبّق تقريب Punch-in كوميدي مفاجئ عند اللقطات المحددة دون أي تجميد.
    """
    src_path = clip_info["path"]
    best_start = float(clip_info["best_start"])
    src_dur = float(clip_info["src_duration"])
    duration = float(shot_cfg["duration"])
    is_snap = bool(shot_cfg.get("snap_zoom", False)) and duration >= 1.25

    needs_loop = src_dur < (best_start + duration + 0.10)
    if needs_loop:
        input_args = ["-stream_loop", "-1", "-i", src_path]
        seek_after = []
    else:
        input_args = ["-ss", f"{best_start:.3f}", "-i", src_path]
        seek_after = []

    color_grade = "eq=contrast=1.04:saturation=1.08:brightness=0.01,format=yuv420p,setsar=1"

    if is_snap:
        # تقريب كوميدي مفاجئ ونظيف (Snap Punch-in Cut) بتقسيم سريع على CPU
        split_t = round(duration * 0.38, 3)
        fc = (
            f"[0:v]fps={config.FPS},setpts=PTS-STARTPTS,split=2[v1][v2];"
            f"[v1]trim=0:{split_t:.3f},setpts=PTS-STARTPTS,"
            f"scale={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}[p1];"
            f"[v2]trim={split_t:.3f}:{duration:.3f},setpts=PTS-STARTPTS,"
            f"scale=1242:2208:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}[p2];"
            f"[p1][p2]concat=n=2:v=1:a=0,{color_grade}[vout]"
        )
        run_cmd([
            "ffmpeg", "-y", *input_args, *seek_after,
            "-filter_complex", fc,
            "-map", "[vout]",
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", str(config.FPS),
            "-an",
            out_clip,
        ], f"build_real_shot_snap_{shot_idx}")
    else:
        vf = (
            f"fps={config.FPS},"
            f"scale={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={config.VIDEO_WIDTH}:{config.VIDEO_HEIGHT},"
            f"{color_grade}"
        )
        run_cmd([
            "ffmpeg", "-y", *input_args, *seek_after,
            "-vf", vf,
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", str(config.FPS),
            "-an",
            out_clip,
        ], f"build_real_shot_{shot_idx}")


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
                if start_sec <= 5.0:
                    return True
    return False


def _opencv_visual_scan(video_path: str, duration: float) -> tuple:
    """الطبقة الرابعة من السكانار: قياس الحدة والحركة الحقيقية وتكوين شبكة 6 لقطات للمراجعة البصرية."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV could not open rendered video.", None

    try:
        sample_count = 16
        step = max(0.3, (duration - 0.5) / sample_count)
        laplacians = []
        motion_diffs = []
        prev_gray = None

        for i in range(sample_count):
            t_sec = min(duration - 0.15, 0.25 + i * step)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            std_val = float(gray.std())
            if std_val < 8.0:
                return False, f"Blank/solid frame detected at {t_sec:.1f}s (std={std_val:.1f}).", None

            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            laplacians.append(lap)

            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                motion_diffs.append(diff)
            prev_gray = gray

        if len(laplacians) < 6:
            return False, "Too few readable video frames during OpenCV scan.", None

        avg_lap = float(np.mean(laplacians))
        avg_motion = float(np.mean(motion_diffs)) if motion_diffs else 0.0

        if avg_lap < config.MIN_VIDEO_LAPLACIAN:
            return False, f"Low visual sharpness (Laplacian={avg_lap:.1f} < {config.MIN_VIDEO_LAPLACIAN}).", None
        if avg_motion < config.MIN_CLIP_MOTION:
            return False, f"Static/low-motion video detected (avg_diff={avg_motion:.2f}).", None

        # التقاط 6 لقطات موزعة عبر الفيديو لتكوين شبكة 3x2 لفحص Groq Vision النهائي
        grid_fracs = [0.08, 0.24, 0.42, 0.58, 0.76, 0.91]
        thumbs = []
        for frac in grid_fracs:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.2, duration * frac) * 1000.0)
            ok, fr = cap.read()
            if ok and fr is not None:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                thumbs.append(Image.fromarray(rgb).resize((320, 568), Image.Resampling.LANCZOS))

        grid_bytes = None
        if len(thumbs) == 6:
            sheet = Image.new("RGB", (960, 1136), (12, 12, 12))
            for idx, im in enumerate(thumbs):
                col = idx % 3
                row = idx // 3
                sheet.paste(im, (col * 320, row * 568))
            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=82)
            grid_bytes = buf.getvalue()

        return True, {"avg_laplacian": round(avg_lap, 1), "avg_motion": round(avg_motion, 2)}, grid_bytes
    finally:
        cap.release()


def qa_scan_video(video_path: str, ass_path: str, episode: dict, work_dir: str) -> tuple:
    """السكانار الشامل (6 طبقات): فحص تقني + صوت + سواد/تجمد + OpenCV + Whisper + مراجعة Groq Vision النهائية."""
    report = {}

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 300_000:
        return False, "Rendered file missing or too small (<300 KB)."

    # 1. الفحص التقني عبر FFprobe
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
        return False, f"Duration {duration:.1f}s outside optimal Shorts range ({config.MIN_DURATION}-{config.MAX_DURATION}s)."

    v_dur = float(v_stream.get("duration") or duration)
    a_dur = float(a_stream.get("duration") or duration)
    if abs(v_dur - a_dur) > 0.75:
        return False, f"Audio/Video duration mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
    report["duration_sec"] = round(duration, 2)

    # 2. فحص الصوت والموسيقى (volumedetect)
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
    if mean_db < -30.0 or max_db < -10.0:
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
        return False, f"Frozen frame detected for {max(freeze_durs):.2f}s (limit {config.MAX_FREEZE_SEC}s)."
    report["black_ratio"] = round(black_ratio, 4)

    # 4. فحص OpenCV للحدة والحركة الفعلية
    cv_ok, cv_data, grid_bytes = _opencv_visual_scan(video_path, duration)
    if not cv_ok:
        return False, str(cv_data)
    report.update(cv_data)

    # 5. فحص الصوت والترجمة النهائية عبر Faster-Whisper
    if not _check_captions_in_first_5s(ass_path):
        return False, "No active captions found in the first 5 seconds."

    qa_wav = os.path.join(work_dir, "qa_final_audio.wav")
    run_cmd([
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", qa_wav,
    ], "qa_extract_audio")

    final_words = media.transcribe_words(qa_wav)
    if len(final_words) < 30:
        return False, f"Transcribed speech too short ({len(final_words)} words)."

    first_start = final_words[0][1]
    last_end = final_words[-1][2]
    if first_start > 4.0:
        return False, f"Speech starts too late ({first_start:.2f}s > 4.0s)."
    if last_end > duration - 0.04:
        return False, f"Abrupt audio cut at ending ({last_end:.2f}s / {duration:.2f}s)."
    if duration - last_end > 2.8:
        return False, f"Dead silence at ending ({duration - last_end:.2f}s)."

    report["transcribed_words"] = len(final_words)
    report["first_word_sec"] = round(first_start, 2)
    report["last_word_sec"] = round(last_end, 2)

    # 6. المراجعة البصرية النهائية لشبكة اللقطات عبر Groq Vision
    if grid_bytes:
        vis_ok, vis_info = media.verify_final_contact_sheet(grid_bytes, episode)
        if not vis_ok:
            return False, str(vis_info)
        report.update(vis_info)

    print(
        f"[QA SCANNER 6/6] PASSED | {duration:.1f}s | Laplacian={report['avg_laplacian']} | "
        f"Motion={report['avg_motion']} | Audio={mean_db}dB | Words={len(final_words)} | "
        f"Vision={report.get('vision_final_score', 'ok')}"
    )
    return True, report


def produce_and_queue_video(run_idx: int) -> bool:
    """ينتج فيديو كوميدياً بمقاطع حقيقية متحركة 100%، يمرره عبر السكانار السداسي، ويحفظه فقط عند النجاح."""
    work_dir = os.path.join(config.WORK_DIR, f"ep_{run_idx}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    try:
        print(f"\n=== Producing Real-Video Comedy Short Candidate #{run_idx} ===")

        # 1. العقل المزدوج (كاتب الكوميديا + المدقق الذكي للسيناريو)
        episode = brain.generate_episode()
        beats = episode["narration_beats"]
        voice_id = episode.get("voice_id", "en-US-AndrewMultilingualNeural")
        voice_rate = episode.get("voice_rate", "+8%")
        species_tag = episode["species_tag"]
        star_animal = episode["star_animal"]

        # 2. توليد الجمل الصوتية بضمير المتكلم
        beat_wavs = []
        for b_idx, beat in enumerate(beats):
            wav_p = os.path.join(work_dir, f"beat_{b_idx:02d}.wav")
            wav_p, b_dur = media.generate_audio_beat(
                beat["text"], wav_p, voice_id=voice_id, voice_rate=voice_rate
            )
            beat_wavs.append(wav_p)
            print(f"[Audio] Beat {b_idx + 1}/{len(beats)} ({beat['pace']} | sfx={beat['sfx']}): {b_dur:.2f}s")

        # 3. دمج الصوت مع الموسيقى الكوميدية والمؤثرات الصوتية وتخطيط اللقطات
        voice_master, mixed_master, beat_durs, total_audio_dur = _build_master_audio_with_bgm_and_sfx(
            beats=beats,
            beat_wavs=beat_wavs,
            music_mood=episode.get("music_mood", "playful_sneaky"),
            work_dir=work_dir,
        )
        shot_plan = _compute_shot_plan(beats, beat_durs, total_audio_dur)
        print(f"[Editor] Total audio: {total_audio_dur:.2f}s | Real-video shots planned: {len(shot_plan)}")

        # 4. جلب وفحص كل مقطع فيديو حقيقي عبر OpenCV + Groq Vision وقصّ أفضل لحظة حركة
        shot_clips = []
        used_video_ids = set()
        for s_idx, shot_cfg in enumerate(shot_plan):
            print(
                f"[Video] Fetching Shot {s_idx + 1}/{len(shot_plan)} "
                f"({shot_cfg['duration']:.2f}s | snap={shot_cfg['snap_zoom']} | q={shot_cfg['search_queries'][:2]})"
            )
            raw_p = os.path.join(work_dir, f"raw_{s_idx:02d}.mp4")
            clip_p = os.path.join(work_dir, f"shot_{s_idx:02d}.mp4")

            clip_info = media.fetch_verified_real_clip(
                search_queries=shot_cfg["search_queries"],
                species_tag=species_tag,
                star_animal=star_animal,
                expectation=shot_cfg["visual_expectation"],
                target_dur=shot_cfg["duration"],
                out_raw_path=raw_p,
                used_ids=used_video_ids,
            )
            build_real_video_shot(clip_info, clip_p, shot_cfg, s_idx)
            shot_clips.append(clip_p)

        # 5. دمج جميع اللقطات الحقيقية بدقة كاملة
        concat_txt = os.path.join(work_dir, "shots_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for cp in shot_clips:
                safe_cp = os.path.abspath(cp).replace("\\", "/")
                f.write(f"file '{safe_cp}'\n")

        silent_video = os.path.join(work_dir, "video_silent.mp4")
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", silent_video,
        ], "concat_real_shots")

        # 6. توليد الترجمة التفاعلية + عنوان الهوك من الصوت الصافي
        ass_path = os.path.join(work_dir, "captions.ass")
        media.generate_dynamic_ass(
            voice_wav=voice_master,
            ass_path=ass_path,
            hook_overlay=episode.get("hook_overlay", ""),
        )

        # 7. حرق الترجمة ودمج الصوت النهائي (تعليق + موسيقى + مؤثرات)
        candidate_mp4 = os.path.join(work_dir, "candidate_final.mp4")
        ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
        run_cmd([
            "ffmpeg", "-y",
            "-i", silent_video,
            "-i", mixed_master,
            "-vf", f"ass='{ass_escaped}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            candidate_mp4,
        ], "render_final_candidate")

        # 8. تمرير الفيديو النهائي عبر السكانار السداسي الشامل
        passed, qa_result = qa_scan_video(candidate_mp4, ass_path, episode, work_dir)
        if not passed:
            print(f"[QA SCANNER] BLOCKED VIDEO: {qa_result}")
            return False

        # 9. اعتماد الفيديو ونقله إلى Ready_To_Publish + تسجيل التاريخ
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
            "hook_overlay": episode.get("hook_overlay", ""),
            "description": episode["description"],
            "pinned_comment": episode["pinned_comment"],
            "format_type": episode.get("format_type", ""),
            "character_id": episode.get("character_id", ""),
            "star_animal": star_animal,
            "species_tag": species_tag,
            "music_mood": episode.get("music_mood", ""),
            "topic_fingerprint": episode.get("topic_fingerprint", ""),
            "shots_count": len(shot_plan),
            "brain_qa_score": episode.get("brain_qa_score"),
            "qa_report": qa_result,
        }
        with open(queued_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        brain.record_episode_history(episode, f"{base_name}.mp4")
        print(f"[Queue] SAVED READY REAL-VIDEO SHORT: {queued_mp4} | Title: {episode['title']}")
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
    print(f"\n=== Stage 1 Summary: {produced}/{to_produce} QA-approved real-video Short(s) queued ===")

    if produced == 0:
        raise RuntimeError("Stage 1 failed to queue any QA-approved video.")


if __name__ == "__main__":
    main()
