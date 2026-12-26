"""Automated 9:16 (1080x1920) YouTube Shorts cover/thumbnail generator using OpenCV + Pillow.

Extracts the sharpest, highest-energy frame from the simulation and applies a crisp,
high-CTR scientific cover overlay (ASCII-only text to prevent missing-glyph boxes on DejaVuSans),
saved as an optimized JPEG strictly under YouTube's 2 MB mobile/API limit.
"""

import os
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import config


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _ascii_headline(text: str) -> str:
    clean = re.sub(r"[^\x20-\x7E]", " ", str(text or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean.upper()[:40] or "PHYSICS LAB"


def _extract_best_frame_bgr(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Thumbnail generator could not open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = frame_count / float(max(1.0, fps))
        if dur < 1.0:
            dur = 10.0

        # Sample peak visual progression zone (38% to 84% of runtime)
        best_frame = None
        best_score = -1.0
        for frac in (0.38, 0.48, 0.56, 0.64, 0.72, 0.80, 0.86):
            cap.set(cv2.CAP_PROP_POS_MSEC, dur * frac * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            roi = frm[430:1450, 70:1010]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            score = brightness * 0.6 + contrast * 1.4 + min(220.0, sharpness * 0.25)
            if score > best_score:
                best_score = score
                best_frame = frm.copy()

        if best_frame is None:
            raise RuntimeError("No readable candidate frames found for thumbnail.")
        return best_frame
    finally:
        cap.release()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        cand = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:3]


def generate_shorts_thumbnail(
    video_path: str,
    out_jpg_path: str,
    headline: str,
    badge: str = "PHYSICS LAB",
    accent_rgb: list = None,
) -> dict:
    """Create a 1080x1920 9:16 JPEG thumbnail (< 1.8 MB) for YouTube Shorts thumbnails.set."""
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    accent = tuple(int(c) for c in (accent_rgb or [0, 220, 255])[:3])

    frame_bgr = _extract_best_frame_bgr(video_path)
    if frame_bgr.shape[1] != W or frame_bgr.shape[0] != H:
        frame_bgr = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)

    # Slight contrast boost on the pure-black neon simulation for small mobile grids
    boosted = cv2.convertScaleAbs(frame_bgr, alpha=1.14, beta=4)
    # Mask original video header/footer cleanly so cover text & watermark never double-overlap
    img = Image.fromarray(cv2.cvtColor(boosted, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rectangle([0, 0, W, 425], fill=(0, 0, 0, 255))
    odraw.rectangle([0, H - 280, W, H], fill=(0, 0, 0, 255))
    # Soft fade edges into the glowing simulation
    for y in range(425, 495):
        alpha = int(200 * (1.0 - (y - 425) / 70.0))
        odraw.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))
    for y in range(H - 340, H - 280):
        alpha = int(200 * ((y - (H - 340)) / 60.0))
        odraw.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    # Top pill badge
    b_text = _ascii_headline(badge)[:28]
    b_font = _load_font(30, bold=True)
    bb = draw.textbbox((0, 0), b_text, font=b_font)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    px0 = (W - bw) // 2 - 28
    px1 = (W + bw) // 2 + 28
    draw.rounded_rectangle([px0, 96, px1, 96 + bh + 28], radius=24, fill=(accent[0], accent[1], accent[2], 235))
    draw.text(((W - bw) // 2, 108), b_text, fill=(6, 10, 18), font=b_font)

    # Bold high-CTR headline
    h_text = _ascii_headline(headline)
    h_font = _load_font(74, bold=True)
    lines = _wrap_text(draw, h_text, h_font, W - 120)
    if len(lines) >= 3:
        h_font = _load_font(62, bold=True)
        lines = _wrap_text(draw, h_text, h_font, W - 120)

    cur_y = 205
    for ln in lines:
        lbb = draw.textbbox((0, 0), ln, font=h_font)
        lw, lh = lbb[2] - lbb[0], lbb[3] - lbb[1]
        tx = (W - lw) // 2
        draw.text((tx + 4, cur_y + 4), ln, fill=(0, 0, 0, 220), font=h_font)
        draw.text((tx, cur_y), ln, fill=(250, 252, 255), font=h_font)
        cur_y += lh + 18

    # Accent divider + bottom watermark
    draw.rounded_rectangle([W // 2 - 90, cur_y + 10, W // 2 + 90, cur_y + 20], radius=5, fill=accent)
    wm_font = _load_font(34, bold=True)
    wm_text = config.CHANNEL_HANDLE
    wbb = draw.textbbox((0, 0), wm_text, font=wm_font)
    draw.text(((W - (wbb[2] - wbb[0])) // 2, H - 180), wm_text, fill=(220, 232, 248), font=wm_font)

    rgb = img.convert("RGB")
    max_bytes = 1_850_000
    saved_size = 0
    for q in (90, 82, 74, 66):
        rgb.save(out_jpg_path, format="JPEG", quality=q, optimize=True)
        saved_size = os.path.getsize(out_jpg_path)
        if saved_size <= max_bytes:
            break

    if saved_size > 2_000_000:
        raise RuntimeError(f"Generated thumbnail exceeds 2MB cap ({saved_size} bytes).")

    print(f"[Thumbnail] Generated 9:16 cover: {out_jpg_path} ({saved_size // 1024} KB)", flush=True)
    return {"path": out_jpg_path, "width": W, "height": H, "size_bytes": saved_size}
