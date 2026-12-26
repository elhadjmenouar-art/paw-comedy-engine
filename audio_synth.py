"""Procedural harmonic audio synthesis and single-pass mastering with exact duration trimming."""

import math
import os
import re
import shutil
import subprocess
import wave
import numpy as np
import config

_SCALES_MIDI = {
    "c_major_pent": [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93],
    "d_major_pent": [50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86, 88, 90, 93, 95],
    "f_lydian_pent": [53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77, 79, 81, 84, 86, 89, 91, 93, 96, 98],
    "a_minor_pent": [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91],
    "g_major_pent": [43, 45, 47, 50, 52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86, 88],
    "e_minor_pent": [40, 43, 45, 47, 50, 52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86],
}


def _run_cmd(cmd: list, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def scale_freq(scale_id: str, degree: int) -> float:
    notes = _SCALES_MIDI.get(scale_id, _SCALES_MIDI["c_major_pent"])
    idx = max(0, min(len(notes) - 1, int(degree)))
    return 440.0 * (2.0 ** ((float(notes[idx]) - 69.0) / 12.0))


def _make_note_wave(sr: int, freq: float, instrument: str) -> np.ndarray:
    if instrument == "tactile_pop":
        dur = 0.115
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.0018) * np.exp(-t / 0.024)
        f_sweep = freq * (1.0 + 0.18 * np.exp(-t / 0.009))
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / float(sr)
        sig = (
            0.74 * np.sin(phase)
            + 0.20 * np.sin(phase * 2.0) * np.exp(-t / 0.014)
            + 0.10 * np.sin(phase * 3.12) * np.exp(-t / 0.007)
        ) * env
        return sig.astype(np.float32)

    if instrument == "warm_sub":
        dur = 0.48
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t / 0.15)
        f0 = max(55.0, min(145.0, freq * 0.25))
        sig = (0.82 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * f0 * 2.0 * t)) * env
        return sig.astype(np.float32)

    if instrument == "crystal_tap":
        dur = 0.14
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.032)
        sig = (
            0.76 * np.sin(2.0 * np.pi * freq * t)
            + 0.24 * np.sin(2.0 * np.pi * (freq * 2.52) * t) * np.exp(-t / 0.015)
        ) * env
        return sig.astype(np.float32)

    if instrument == "portal_chime":
        dur = 0.56
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.004)
        shimmer = 1.0 + 0.003 * np.sin(2.0 * np.pi * 6.0 * t)
        sig = (
            0.62 * np.sin(2.0 * np.pi * freq * shimmer * t) * np.exp(-t / 0.20)
            + 0.26 * np.sin(2.0 * np.pi * (freq * 1.5) * t) * np.exp(-t / 0.14)
            + 0.12 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.07)
        ) * atk
        return sig.astype(np.float32)

    if instrument == "crystal_bell":
        dur = 0.72
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.003)
        sig = (
            0.66 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.24)
            + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.14)
            + 0.11 * np.sin(2.0 * np.pi * (freq * 2.756) * t) * np.exp(-t / 0.08)
        ) * atk
        return sig.astype(np.float32)

    if instrument == "kalimba":
        dur = 0.64
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.0025)
        pluck = 0.11 * np.sin(2.0 * np.pi * (freq * 6.2) * t) * np.exp(-t / 0.009)
        sig = (
            0.76 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.22)
            + 0.18 * np.sin(2.0 * np.pi * (freq * 2.95) * t) * np.exp(-t / 0.055)
            + pluck
        ) * atk
        return sig.astype(np.float32)

    # Warm acoustic marimba
    dur = 0.56
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    atk = np.minimum(1.0, t / 0.003)
    mallet = 0.09 * np.sin(2.0 * np.pi * (freq * 2.72) * t) * np.exp(-t / 0.008)
    sig = (
        0.78 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.17)
        + 0.18 * np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t / 0.045)
        + 0.06 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.09)
        + mallet
    ) * atk
    return sig.astype(np.float32)


def _heal_audio_pre_mux(wav_path: str, expected_dur: float) -> dict:
    sr = 44100
    probe = _run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        wav_path,
    ], timeout=30)
    actual_dur = float((probe.stdout or "0").strip() or 0.0)
    healed = []

    if abs(actual_dur - expected_dur) > 0.08:
        fixed_wav = wav_path + ".durfix.wav"
        res = _run_cmd([
            "ffmpeg", "-y", "-i", wav_path,
            "-af", f"apad=whole_dur={expected_dur:.4f},atrim=0:{expected_dur:.4f}",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
            fixed_wav,
        ], timeout=45)
        if res.returncode == 0 and os.path.exists(fixed_wav):
            shutil.move(fixed_wav, wav_path)
            healed.append(f"duration_aligned({actual_dur:.2f}s->{expected_dur:.2f}s)")

    vol_res = _run_cmd([
        "ffmpeg", "-v", "info", "-i", wav_path,
        "-af", "volumedetect", "-f", "null", "-",
    ], timeout=30)
    mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    max_m = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    if not mean_m or not max_m:
        raise RuntimeError("Gate 2 FAILED: synthesized audio track is unreadable or silent.")

    mean_db = float(mean_m.group(1))
    max_db = float(max_m.group(1))

    if mean_db < -24.5 or max_db < -7.0 or max_db > -0.3:
        re_wav = wav_path + ".gainfix.wav"
        res = _run_cmd([
            "ffmpeg", "-y", "-i", wav_path,
            "-af", f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=9,alimiter=limit=0.92",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
            re_wav,
        ], timeout=45)
        if res.returncode == 0 and os.path.exists(re_wav):
            shutil.move(re_wav, wav_path)
            healed.append(f"loudness_healed(mean={mean_db}dB,max={max_db}dB)")
            vol2 = _run_cmd([
                "ffmpeg", "-v", "info", "-i", wav_path,
                "-af", "volumedetect", "-f", "null", "-",
            ], timeout=30)
            m2 = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol2.stderr or "")
            x2 = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", vol2.stderr or "")
            if m2 and x2:
                mean_db, max_db = float(m2.group(1)), float(x2.group(1))

    if mean_db < -28.0:
        raise RuntimeError(f"Gate 2 FAILED: audio remains too quiet after healing ({mean_db}dB).")

    print(
        f"[Scanner Gate 2] Pre-Mux Audio PASSED | mean={mean_db}dB | max={max_db}dB | "
        f"healed={healed or 'none'}",
        flush=True,
    )
    return {"mean_db": mean_db, "max_db": max_db, "audio_healed": healed}


def synthesize_event_audio_wav(
    events: list,
    total_dur: float,
    out_wav: str,
    is_loop: bool = False,
) -> dict:
    sr = 44100
    n_total = max(sr, int(round(total_dur * sr)))
    stereo = np.zeros((n_total, 2), dtype=np.float32)
    cache = {}

    clean_events = []
    seen_buckets = {}
    for ev in events:
        if len(ev) != 5:
            continue
        t_sec, freq, amp, pan, inst = ev
        if not (math.isfinite(t_sec) and math.isfinite(freq) and math.isfinite(amp) and math.isfinite(pan)):
            continue
        if t_sec < 0.0 or t_sec >= total_dur or freq < 35.0 or freq > 6500.0 or amp <= 0.0:
            continue
        bkey = (int(t_sec * 160), round(float(freq), 0), str(inst))
        cnt = seen_buckets.get(bkey, 0)
        if cnt >= 2:
            continue
        seen_buckets[bkey] = cnt + 1
        clean_events.append((float(t_sec), float(freq), float(amp), float(pan), str(inst)))

    if len(clean_events) < 20:
        raise RuntimeError(f"Gate 2 FAILED: insufficient valid musical events ({len(clean_events)}).")

    for t_sec, freq, amp, pan, inst in clean_events:
        key = (round(freq, 1), inst)
        wave_mono = cache.get(key)
        if wave_mono is None:
            wave_mono = _make_note_wave(sr, freq, inst)
            cache[key] = wave_mono

        idx0 = int(round(t_sec * sr))
        pan_c = max(-0.75, min(0.75, pan))
        g_l = amp * math.sqrt(0.5 * (1.0 - pan_c))
        g_r = amp * math.sqrt(0.5 * (1.0 + pan_c))

        wlen = len(wave_mono)
        end_idx = idx0 + wlen
        if end_idx <= n_total:
            stereo[idx0:end_idx, 0] += wave_mono * g_l
            stereo[idx0:end_idx, 1] += wave_mono * g_r
        else:
            first_part = n_total - idx0
            if first_part > 0:
                stereo[idx0:n_total, 0] += wave_mono[:first_part] * g_l
                stereo[idx0:n_total, 1] += wave_mono[:first_part] * g_r
            if is_loop:
                rem = min(wlen - first_part, n_total)
                if rem > 0:
                    stereo[0:rem, 0] += wave_mono[first_part:first_part + rem] * g_l
                    stereo[0:rem, 1] += wave_mono[first_part:first_part + rem] * g_r

    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-5:
        raise RuntimeError("Gate 2 FAILED: audio synthesis produced silence.")

    stereo = np.tanh(stereo / max(1.0, peak * 0.42)) * 0.85

    fade_n = min(int(sr * 0.012), n_total // 20)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        stereo[:fade_n] *= ramp
        stereo[-fade_n:] *= ramp[::-1]

    raw_wav = out_wav + ".raw.wav"
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(raw_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Trim the 82ms aecho tail right inside the single-pass mastering filtergraph
    res = _run_cmd([
        "ffmpeg", "-y", "-i", raw_wav,
        "-af", (
            "highpass=f=38,lowpass=f=12500,"
            "aecho=0.82:0.86:48|82:0.20|0.12,"
            f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=10"
        ),
        "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=60)
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"Audio mastering failed: {res.stderr[-250:]}")

    heal_info = _heal_audio_pre_mux(out_wav, total_dur)
    return {
        "audio_events": len(clean_events),
        "duration_sec": round(total_dur, 2),
        **heal_info,
    }
