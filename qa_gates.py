"""Pre-render and pre-mux visual QA gates using the real thresholds defined in config.py."""

import os
import re
import subprocess
import cv2
import numpy as np
import config


def _run_cmd(cmd: list, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe_and_heal_before_render(render_frame, total_dur: float, n_frames: int) -> dict:
    W, H, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.FPS
    probe_ts = [total_dur * 0.15, total_dur * 0.50, total_dur * 0.85]
    roi_means, hdr_means = [], []

    for pt in probe_ts:
        fi = min(n_frames - 1, max(1, int(round(pt * fps))))
        frm = render_frame(pt, fi, n_frames)
        if frm is None or frm.shape != (H, W, 3) or frm.dtype != np.uint8:
            raise RuntimeError("Scanner Gate 1 FAILED: invalid probe frame shape or dtype.")
        hdr = cv2.cvtColor(frm[155:390, 60:1020], cv2.COLOR_BGR2GRAY)
        roi = cv2.cvtColor(frm[420:1460, 60:1020], cv2.COLOR_BGR2GRAY)
        hdr_means.append(float(np.mean(hdr)))
        roi_means.append(float(np.mean(roi)))

    t_m1 = total_dur * 0.50
    t_m2 = min(total_dur - 0.2, t_m1 + 0.50)
    f1 = render_frame(t_m1, int(round(t_m1 * fps)), n_frames)
    f2 = render_frame(t_m2, int(round(t_m2 * fps)), n_frames)
    g1 = cv2.cvtColor(cv2.resize(f1[440:1440, 80:1000], (200, 220)), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.resize(f2[440:1440, 80:1000], (200, 220)), cv2.COLOR_BGR2GRAY)
    probe_motion = float(np.mean(cv2.absdiff(g1, g2)))

    avg_hdr = float(np.mean(hdr_means))
    avg_roi = float(np.mean(roi_means))

    if avg_hdr < 1.8:
        raise RuntimeError(f"Scanner Gate 1 FAILED: header text missing/unreadable ({avg_hdr:.2f}).")
    if probe_motion < 0.20:
        raise RuntimeError(f"Scanner Gate 1 FAILED: simulation shows no motion ({probe_motion:.2f}).")

    auto_gain = 1.0
    if avg_roi < 4.5:
        auto_gain = min(1.45, max(1.12, 6.0 / max(1.0, avg_roi)))
    elif avg_roi > 148.0:
        auto_gain = 0.80

    print(
        f"[Scanner Gate 1] Pre-Flight 3-Frame Probe PASSED | hdr={avg_hdr:.2f} | "
        f"roi_b={avg_roi:.2f} | motion={probe_motion:.2f} | auto_gain={auto_gain:.2f}",
        flush=True,
    )
    return {
        "probe_header_b": round(avg_hdr, 2),
        "probe_roi_b": round(avg_roi, 2),
        "probe_motion": round(probe_motion, 2),
        "auto_gain": round(auto_gain, 2),
    }


def pre_mux_visual_integrity_check(visual_mp4: str, avg_b: float, avg_m: float, blank_hits: int) -> dict:
    """Validate raw visual MP4 before final muxing using config thresholds directly."""
    if not os.path.exists(visual_mp4) or os.path.getsize(visual_mp4) < 300_000:
        raise RuntimeError("Scanner Gate 3 FAILED: raw visual MP4 missing or too small.")
    if blank_hits > 1:
        raise RuntimeError(f"Scanner Gate 3 FAILED: detected {blank_hits} blank/black sample frames.")
    if avg_b < config.MIN_ROI_BRIGHTNESS:
        raise RuntimeError(f"Scanner Gate 3 FAILED: rendered ROI too dark ({avg_b}).")
    if avg_m < config.MIN_ROI_MOTION:
        raise RuntimeError(f"Scanner Gate 3 FAILED: rendered motion too low ({avg_m}).")

    max_allowed_freeze = float(config.MAX_FREEZE_SEC)
    frz_res = _run_cmd([
        "ffmpeg", "-v", "info", "-i", visual_mp4,
        "-vf", f"crop=960:1040:60:420,freezedetect=n=0.000015:d={max_allowed_freeze}",
        "-an", "-f", "null", "-",
    ], timeout=60)
    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", frz_res.stderr or "")]
    if freeze_durs and max(freeze_durs) > max_allowed_freeze:
        raise RuntimeError(f"Scanner Gate 3 FAILED: frozen central region ({max(freeze_durs):.2f}s).")

    print(
        f"[Scanner Gate 3] Pre-Mux Visual Integrity PASSED | brightness={avg_b} | "
        f"motion={avg_m} | blanks={blank_hits}",
        flush=True,
    )
    return {"blank_samples": blank_hits, "max_freeze_sec": max(freeze_durs) if freeze_durs else 0.0}
