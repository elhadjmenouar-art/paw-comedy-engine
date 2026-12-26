"""Direct resumable YouTube Data API v3 publisher for CortexLabYT.

Uses OAuth2 refresh-token credentials strictly from environment / GitHub Secrets:
- YOUTUBE_CLIENT_ID
- YOUTUBE_CLIENT_SECRET
- YOUTUBE_REFRESH_TOKEN

Features:
- OAuth2 scope verification (--check-oauth) confirming youtube.force-ssl (never prints tokens)
- Strict physics/math niche-lock pre-upload gate with Telegram failure alerts
- Resumable videos.insert upload (June 2026 bucket: 100 uploads/day, 1 unit each)
- Scheduled publishing via status.publishAt (privacyStatus='private' until publishAt)
- Automated 9:16 Shorts custom cover upload via thumbnails.set (50 units, retry on processing)
- Thematic playlist assignment + optional science-emoji first comment
- Quota ledger tracking (Pacific-Time reset) and pipeline_status.json updates
"""

import argparse
import datetime
import glob
import html
import os
import random
import shutil
import sys
import time
from typing import Optional, Tuple
import requests

import config
import engine_facts
import niche_guard
import notifier
import state_store
import thumbnail_gen

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
FORCE_SSL_SCOPE = "https://www.googleapis.com/auth/youtube.force-ssl"
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}


def _build_credentials() -> Credentials:
    if not (
        config.YOUTUBE_CLIENT_ID
        and config.YOUTUBE_CLIENT_SECRET
        and config.YOUTUBE_REFRESH_TOKEN
    ):
        raise RuntimeError(
            "Missing YouTube OAuth secrets (YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET / YOUTUBE_REFRESH_TOKEN)."
        )
    creds = Credentials(
        token=None,
        refresh_token=config.YOUTUBE_REFRESH_TOKEN,
        token_uri=YOUTUBE_TOKEN_URI,
        client_id=config.YOUTUBE_CLIENT_ID,
        client_secret=config.YOUTUBE_CLIENT_SECRET,
    )
    creds.refresh(Request())
    return creds


def build_youtube_oauth_client(creds: Optional[Credentials] = None):
    creds = creds or _build_credentials()
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def check_oauth_scopes() -> dict:
    """Verify OAuth token refreshes cleanly and includes youtube.force-ssl (never logs secret values)."""
    creds = _build_credentials()
    granted_scopes = set()
    try:
        r = requests.get(TOKENINFO_URL, params={"access_token": creds.token}, timeout=15)
        if r.status_code == 200:
            scope_str = str((r.json() or {}).get("scope") or "")
            granted_scopes = {s.strip() for s in scope_str.split() if s.strip()}
    except Exception as exc:
        raise RuntimeError(f"OAuth tokeninfo check failed: {str(exc)[:120]}") from exc

    has_force_ssl = FORCE_SSL_SCOPE in granted_scopes
    youtube = build_youtube_oauth_client(creds)
    ch_resp = youtube.channels().list(part="id,snippet", mine=True).execute()
    state_store.record_quota_spend("general_units", 1)
    items = ch_resp.get("items") or []
    ch_title = (items[0].get("snippet") or {}).get("title", "unknown") if items else "none"
    ch_id = items[0].get("id", "none") if items else "none"

    report = {
        "channel_title": ch_title,
        "channel_id": ch_id,
        "has_force_ssl": has_force_ssl,
        "scopes_count": len(granted_scopes),
        "granted_youtube_scopes": sorted(s for s in granted_scopes if "youtube" in s),
    }
    print(f"[OAuth Check] Channel='{ch_title}' ({ch_id}) | force-ssl={has_force_ssl} | scopes={report['granted_youtube_scopes']}", flush=True)
    if not has_force_ssl:
        raise RuntimeError(
            "OAuth token is missing required scope 'https://www.googleapis.com/auth/youtube.force-ssl' "
            "needed for direct upload, thumbnails.set, and comment replies."
        )
    return report


def _check_local_mp4_ftyp(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 200_000:
        return False
    with open(video_path, "rb") as f:
        head = f.read(32)
    return len(head) >= 12 and b"ftyp" in head


def _resolve_publish_at_utc(preferred_iso: str = "") -> Optional[str]:
    now = datetime.datetime.now(datetime.timezone.utc)
    min_future = now + datetime.timedelta(minutes=20)
    if preferred_iso:
        try:
            dt = datetime.datetime.fromisoformat(preferred_iso.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            if dt >= min_future:
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass

    strategy = state_store.load_json(config.STRATEGY_FILE, {})
    best_hour = strategy.get("best_hour_utc") if isinstance(strategy, dict) else None
    slots = list(config.SCHEDULE_SLOTS_UTC or ["18:00", "14:00", "22:00"])
    if isinstance(best_hour, int) and 0 <= best_hour <= 23:
        p = f"{best_hour:02d}:00"
        slots = [p] + [s for s in slots if s != p]

    for day_offset in range(0, 3):
        day = (now + datetime.timedelta(days=day_offset)).date()
        for slot in slots:
            try:
                hh, mm = [int(x) for x in slot.split(":")]
            except Exception:
                hh, mm = 18, 0
            cand = datetime.datetime(day.year, day.month, day.day, hh, mm, 0, tzinfo=datetime.timezone.utc)
            if cand >= min_future:
                return cand.strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def _load_oldest_queued_item() -> Tuple[Optional[str], Optional[str], Optional[str], Optional[dict]]:
    if not os.path.isdir(config.QUEUE_DIR):
        return None, None, None, None
    mp4_files = sorted(glob.glob(os.path.join(config.QUEUE_DIR, "*.mp4")))
    if not mp4_files:
        return None, None, None, None

    video_path = mp4_files[0]
    stem = os.path.splitext(video_path)[0]
    meta_path = stem + ".json"
    thumb_path = stem + ".jpg"
    metadata = state_store.load_json(meta_path, {}) if os.path.exists(meta_path) else {}

    engine_id = str(metadata.get("engine_id") or "")
    raw_title = str(metadata.get("title") or os.path.basename(stem)).strip()
    title = engine_facts.format_yt_title(raw_title, engine_id, max_len=90) if engine_id else raw_title[:90]
    emoji = engine_facts.get_science_emoji(engine_id)

    desc = str(metadata.get("description") or f"{title}\n\n#shorts #physics #maths #simulation").strip()[:4900]
    playlist_title = str(metadata.get("playlist_title") or engine_facts.get_playlist_title(engine_id))
    tags = metadata.get("tags") or [
        t.lstrip("#") for t in engine_facts.get_hashtags(engine_id, limit=5) if t.lower() != "#shorts"
    ]
    if "shorts" not in [str(t).lower() for t in tags]:
        tags = ["shorts"] + list(tags)

    pinned = str(metadata.get("pinned_comment") or "").strip()
    if pinned and not pinned.startswith(emoji):
        pinned = f"{emoji} {pinned}"

    metadata["title"] = title
    metadata["description"] = desc
    metadata["pinned_comment"] = pinned[:260]
    metadata["playlist_title"] = playlist_title
    metadata["tags"] = [str(t)[:30] for t in tags[:10]]
    metadata["resolved_publish_utc"] = _resolve_publish_at_utc(metadata.get("optimal_publish_utc", ""))
    return video_path, meta_path, thumb_path, metadata


def _ensure_thumbnail(video_path: str, thumb_path: str, meta: dict) -> Optional[str]:
    if os.path.exists(thumb_path) and 10_000 < os.path.getsize(thumb_path) <= 2_000_000:
        return thumb_path
    try:
        series_num = meta.get("series_number")
        badge = f"PHYSICS LAB | SIM #{series_num}" if series_num else "PHYSICS LAB"
        accent = (meta.get("palette") or {}).get("stops_rgb", [[0, 220, 255]])
        accent_rgb = accent[1] if isinstance(accent, list) and len(accent) > 1 else [0, 220, 255]
        headline = meta.get("hook_banner") or meta.get("title") or "PHYSICS SIMULATION"
        thumbnail_gen.generate_shorts_thumbnail(
            video_path=video_path,
            out_jpg_path=thumb_path,
            headline=headline,
            badge=badge,
            accent_rgb=accent_rgb,
        )
        return thumb_path
    except Exception as exc:
        print(f"[Thumbnail] Generation skipped (non-fatal): {str(exc)[:140]}", flush=True)
        return None


def _resumable_upload(youtube, video_path: str, body: dict) -> dict:
    if not state_store.can_spend_quota("video_insert", 1):
        raise RuntimeError("Local YouTube quota ledger reached video_insert daily limit (100/day).")

    media = MediaFileUpload(video_path, mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    retry = 0
    max_retries = 4
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"[YouTube] Upload progress: {int(status.progress() * 100)}%", flush=True)
        except HttpError as err:
            err_text = str(err)
            if err.resp.status in (403, 429) and (
                "quotaExceeded" in err_text or "uploadLimitExceeded" in err_text or "rateLimitExceeded" in err_text
            ):
                state_store.record_quota_spend("video_insert", 1)
                raise RuntimeError(f"YouTube upload quota/limit reached: {err_text[:200]}") from err
            if err.resp.status in RETRIABLE_STATUS_CODES and retry < max_retries:
                retry += 1
                wait = min(30.0, (2 ** retry) + random.random())
                print(f"[YouTube] Transient HTTP {err.resp.status}; retry {retry}/{max_retries} in {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as exc:
            if retry < max_retries:
                retry += 1
                wait = min(30.0, (2 ** retry) + random.random())
                print(f"[YouTube] Transient error; retry {retry}/{max_retries} in {wait:.1f}s: {str(exc)[:100]}", flush=True)
                time.sleep(wait)
                continue
            raise

    state_store.record_quota_spend("video_insert", 1)
    return response


def _is_permanent_thumbnail_error(err_text: str) -> bool:
    low = str(err_text or "").lower()
    is_403 = ("403" in low) or ("forbidden" in low)
    return is_403 and any(k in low for k in ("forbidden", "custom", "verify", "phone", "ineligible"))


def _upload_custom_thumbnail(youtube, video_id: str, thumb_path: Optional[str]) -> Tuple[bool, str]:
    """Upload 9:16 Shorts cover via thumbnails.set (50 units) and return (ok, exact_error)."""
    if not thumb_path or not os.path.exists(thumb_path):
        return False, "thumbnail file missing"
    if not state_store.can_spend_quota("general_units", 50, safety_margin=400):
        return False, "skipped to protect daily quota margin"

    last_err = ""
    for attempt in range(1, 4):
        try:
            media = MediaFileUpload(thumb_path, mimetype="image/jpeg", resumable=False)
            youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
            state_store.record_quota_spend("general_units", 50)
            print(f"[YouTube] Custom 9:16 thumbnail uploaded via thumbnails.set (attempt {attempt}).", flush=True)
            return True, ""
        except HttpError as err:
            last_err = str(err)[:220]
            if err.resp.status == 403 and _is_permanent_thumbnail_error(last_err):
                print(f"[YouTube] thumbnails.set blocked (likely Studio verification): {last_err}", flush=True)
                return False, last_err
            if attempt < 3 and err.resp.status in (400, 404, 429, 500, 503):
                wait = 6 * attempt
                print(f"[YouTube] thumbnails.set attempt {attempt}/3 waiting {wait}s (video processing): {last_err[:120]}", flush=True)
                time.sleep(wait)
                continue
            print(f"[YouTube] thumbnails.set warning: {last_err}", flush=True)
            return False, last_err
        except Exception as exc:
            last_err = str(exc)[:220]
            print(f"[YouTube] thumbnails.set error: {last_err}", flush=True)
            return False, last_err
    return False, last_err


def _ensure_and_assign_playlist(youtube, video_id: str, playlist_title: str) -> Tuple[str, str]:
    """Ensure playlist exists and attach video; return (playlist_title_or_empty, exact_error)."""
    if not playlist_title:
        return "", "playlist_title empty"
    if not state_store.can_spend_quota("general_units", 105, safety_margin=500):
        return "", "skipped to protect daily quota margin"
    try:
        resp = youtube.playlists().list(part="snippet", mine=True, maxResults=50).execute()
        state_store.record_quota_spend("general_units", 1)
        playlist_id = ""
        for item in resp.get("items") or []:
            t = str((item.get("snippet") or {}).get("title") or "").strip().lower()
            if t == playlist_title.strip().lower():
                playlist_id = item.get("id", "")
                break

        if not playlist_id:
            create_resp = youtube.playlists().insert(
                part="snippet,status",
                body={
                    "snippet": {
                        "title": playlist_title[:140],
                        "description": f"⚛️ Original 60fps physics & math simulations by {config.CHANNEL_HANDLE}.",
                        "defaultLanguage": config.CHANNEL_LANGUAGE,
                    },
                    "status": {"privacyStatus": "public"},
                },
            ).execute()
            state_store.record_quota_spend("general_units", 50)
            playlist_id = create_resp.get("id", "")

        if not playlist_id:
            return "", "playlists.insert returned empty playlist id"

        youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
        state_store.record_quota_spend("general_units", 50)
        return playlist_title, ""
    except Exception as exc:
        err = str(exc)[:220]
        print(f"[YouTube] Playlist assignment error (non-fatal): {err}", flush=True)
        return "", err


def _post_first_comment(youtube, video_id: str, text: str) -> Tuple[bool, str]:
    if not text or not config.AUTO_PIN_FIRST_COMMENT:
        return False, "disabled or empty"
    if not state_store.can_spend_quota("general_units", 50, safety_margin=500):
        return False, "skipped to protect daily quota margin"
    try:
        youtube.commentThreads().insert(
            part="snippet",
            body={
                "snippet": {
                    "videoId": video_id,
                    "topLevelComment": {"snippet": {"textOriginal": text[:300]}},
                }
            },
        ).execute()
        state_store.record_quota_spend("general_units", 50)
        return True, ""
    except Exception as exc:
        err = str(exc)[:220]
        print(f"[YouTube] First comment error (non-fatal): {err}", flush=True)
        return False, err


def _send_upload_success_telegram(
    title: str,
    video_id: str,
    video_url: str,
    publish_at: Optional[str],
    size_mb: float,
    thumb_ok: bool,
    thumb_err: str,
    playlist_name: str,
    playlist_err: str,
    comment_ok: bool,
    comment_deferred: bool,
) -> bool:
    sched_lbl = publish_at or "Immediate (public)"
    if thumb_ok:
        thumb_lbl = "✅ Set"
    elif _is_permanent_thumbnail_error(thumb_err):
        thumb_lbl = "Skipped (403 — Intermediate features unverified)"
    else:
        thumb_lbl = f"⏳ Pending retry ({thumb_err[:90] or 'processing'})"
    pl_lbl = f"✅ {playlist_name}" if playlist_name else f"⏳ Pending retry ({playlist_err[:90] or 'error'})"
    cmt_lbl = "✅ Posted" if comment_ok else ("⏳ Deferred until public" if comment_deferred else "Skipped")
    msg = (
        f"✅ <b>CortexLabYT Upload Successful</b>\n"
        f"<b>Title:</b> {html.escape(title, quote=False)}\n"
        f"<b>Link:</b> {html.escape(video_url, quote=False)} (<code>{video_id}</code>)\n"
        f"<b>Schedule:</b> <code>{html.escape(sched_lbl, quote=False)}</code> | <b>Size:</b> {size_mb:.2f} MB\n"
        f"<b>Thumbnail:</b> {html.escape(thumb_lbl, quote=False)}\n"
        f"<b>Playlist:</b> {html.escape(pl_lbl, quote=False)}\n"
        f"<b>First Comment:</b> {html.escape(cmt_lbl, quote=False)}\n"
        f"<b>Quota:</b> {html.escape(state_store.format_quota_summary(), quote=False)}"
    )
    return notifier.send_telegram_message(msg)


def _preserve_pending_thumbnail(video_id: str, thumb_path: Optional[str]) -> str:
    if not thumb_path or not os.path.exists(thumb_path):
        return ""
    os.makedirs(config.PENDING_THUMBS_DIR, exist_ok=True)
    dest = os.path.join(config.PENDING_THUMBS_DIR, f"{video_id}.jpg")
    shutil.copy2(thumb_path, dest)
    return dest


def _cleanup_published_files(*paths: str):
    for p in paths:
        if p and os.path.exists(p):
            os.remove(p)
            print(f"[Cleanup] Removed published file: {p}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="CortexLabYT Direct YouTube Data API v3 Publisher")
    parser.add_argument("--check-oauth", action="store_true", help="Verify OAuth refresh and youtube.force-ssl scope")
    args = parser.parse_args()

    if args.check_oauth:
        try:
            check_oauth_scopes()
            return
        except Exception as exc:
            notifier.send_telegram_alert("Stage 2 OAuth", "Scope verification failed", str(exc))
            raise

    if config.PAUSE_PIPELINE:
        print("[Publisher] PAUSE_PIPELINE is enabled. Fast Early-Exit.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "paused", "uploaded": 0})
        sys.exit(0)

    if not (config.YOUTUBE_CLIENT_ID and config.YOUTUBE_CLIENT_SECRET and config.YOUTUBE_REFRESH_TOKEN):
        print("[Publisher] YouTube OAuth secrets are not fully configured. Skipping cleanly.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "skipped_missing_oauth", "uploaded": 0})
        sys.exit(0)

    video_path, meta_path, thumb_path, meta = _load_oldest_queued_item()
    if not video_path:
        print("[Publisher] Ready_To_Publish queue is empty. Fast Early-Exit.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "skipped_queue_empty", "uploaded": 0})
        sys.exit(0)

    if not _check_local_mp4_ftyp(video_path):
        err = f"Local video failed MP4 ftyp integrity check: {video_path}"
        state_store.update_pipeline_status("stage2", {"status": "failed", "uploaded": 0, "errors": [err]})
        notifier.send_telegram_alert("Stage 2", "Blocked corrupted MP4", err)
        raise RuntimeError(err)

    # Strict Niche-Lock gate before touching YouTube API
    niche_ok, niche_reason = niche_guard.validate_episode_niche_lock(
        engine_id=str(meta.get("engine_id") or ""),
        title=meta["title"],
        description=meta["description"],
        category_id=config.CHANNEL_CATEGORY_ID,
        tags=meta.get("tags", []),
    )
    if not niche_ok:
        err = f"Niche-lock blocked upload '{os.path.basename(video_path)}': {niche_reason}"
        state_store.update_pipeline_status("stage2", {"status": "blocked_niche", "uploaded": 0, "errors": [err]})
        notifier.send_telegram_alert("Stage 2", "Upload blocked by niche-lock guard", err)
        raise RuntimeError(err)

    resolved_thumb = _ensure_thumbnail(video_path, thumb_path, meta)
    publish_at = meta["resolved_publish_utc"]
    status_obj = {
        "selfDeclaredMadeForKids": False,
        "privacyStatus": "private" if publish_at else "public",
    }
    if publish_at:
        status_obj["publishAt"] = publish_at

    body = {
        "snippet": {
            "title": meta["title"],
            "description": meta["description"],
            "tags": meta["tags"],
            "categoryId": config.CHANNEL_CATEGORY_ID,
            "defaultLanguage": config.CHANNEL_LANGUAGE,
            "defaultAudioLanguage": config.CHANNEL_LANGUAGE,
        },
        "status": status_obj,
    }

    size_mb = os.path.getsize(video_path) / (1024.0 * 1024.0)
    print(
        f"[Publisher] Direct YouTube upload: {os.path.basename(video_path)} ({size_mb:.1f} MB) | "
        f"Thumb={bool(resolved_thumb)} | Title='{meta['title']}' | Schedule='{publish_at or 'immediate_public'}'",
        flush=True,
    )

    if config.DRY_RUN_PUBLISH:
        print("[Publisher] DRY_RUN_PUBLISH=true; validated payload, niche-lock & thumbnail; skipping remote upload.", flush=True)
        state_store.update_pipeline_status(
            "stage2",
            {
                "status": "dry_run",
                "uploaded": 0,
                "title": meta["title"],
                "thumbnail_ready": bool(resolved_thumb),
                "publish_at_utc": publish_at or "immediate_public",
            },
        )
        return

    try:
        oauth_info = check_oauth_scopes()
        youtube = build_youtube_oauth_client()
        resp = _resumable_upload(youtube, video_path, body)
        video_id = str(resp.get("id") or "")
        if not video_id:
            raise RuntimeError(f"YouTube videos.insert returned no video ID: {resp}")

        video_url = f"https://youtube.com/shorts/{video_id}"
        thumb_ok, thumb_err = _upload_custom_thumbnail(youtube, video_id, resolved_thumb)
        playlist_name, playlist_err = _ensure_and_assign_playlist(youtube, video_id, meta.get("playlist_title", ""))

        comment_ok, comment_err = False, ""
        comment_deferred = False
        first_comment_text = str(meta.get("pinned_comment") or "").strip()
        if not publish_at and first_comment_text and config.AUTO_PIN_FIRST_COMMENT:
            comment_ok, comment_err = _post_first_comment(youtube, video_id, first_comment_text)
        elif publish_at and first_comment_text and config.AUTO_PIN_FIRST_COMMENT:
            comment_deferred = True

        # Enqueue unresolved post-publish tasks for Stage 3 retry after YouTube finishes processing
        need_thumb = (
            (not thumb_ok)
            and (not _is_permanent_thumbnail_error(thumb_err))
            and bool(resolved_thumb and os.path.exists(resolved_thumb))
        )
        need_playlist = not bool(playlist_name) and bool(meta.get("playlist_title"))
        need_comment = comment_deferred or (
            not comment_ok and bool(first_comment_text and config.AUTO_PIN_FIRST_COMMENT)
        )
        pending_thumb_path = _preserve_pending_thumbnail(video_id, resolved_thumb) if need_thumb else ""
        if need_thumb or need_playlist or need_comment:
            state_store.enqueue_pending_post_publish(
                {
                    "video_id": video_id,
                    "title": meta["title"],
                    "playlist_title": meta.get("playlist_title", ""),
                    "pinned_comment": first_comment_text,
                    "publish_at_utc": publish_at or "",
                    "thumb_path": pending_thumb_path,
                    "need_thumbnail": need_thumb,
                    "need_playlist": need_playlist,
                    "need_first_comment": need_comment,
                    "thumbnail_error": thumb_err,
                    "playlist_error": playlist_err,
                    "first_comment_error": comment_err,
                    "attempts": 0,
                    "created_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )

        _cleanup_published_files(video_path, meta_path, resolved_thumb or "")
        tg_ok = _send_upload_success_telegram(
            title=meta["title"],
            video_id=video_id,
            video_url=video_url,
            publish_at=publish_at,
            size_mb=size_mb,
            thumb_ok=thumb_ok,
            thumb_err=thumb_err,
            playlist_name=playlist_name,
            playlist_err=playlist_err,
            comment_ok=comment_ok,
            comment_deferred=comment_deferred,
        )
        print(
            f"[Publisher] SUCCESS! ID={video_id} | URL={video_url} | "
            f"ThumbSet={thumb_ok} | Playlist='{playlist_name or 'none'}' | "
            f"FirstComment={comment_ok} (deferred={comment_deferred}) | Telegram={tg_ok}",
            flush=True,
        )
        state_store.update_pipeline_status(
            "stage2",
            {
                "status": "ok",
                "uploaded": 1,
                "video_id": video_id,
                "url": video_url,
                "title": meta["title"],
                "publish_at_utc": publish_at or "immediate_public",
                "thumbnail_set": thumb_ok,
                "thumbnail_error": thumb_err,
                "playlist": playlist_name,
                "playlist_error": playlist_err,
                "first_comment_posted": comment_ok,
                "first_comment_deferred": comment_deferred,
                "first_comment_error": comment_err,
                "telegram_confirmed": tg_ok,
                "oauth_force_ssl": oauth_info["has_force_ssl"],
                "size_mb": round(size_mb, 2),
                "errors": [],
            },
        )
    except Exception as exc:
        err_msg = str(exc)[:240]
        state_store.update_pipeline_status(
            "stage2",
            {"status": "failed", "uploaded": 0, "title": meta["title"], "errors": [err_msg]},
        )
        notifier.send_telegram_alert("Stage 2", f"Upload failed: {meta['title'][:45]}", err_msg)
        raise


if __name__ == "__main__":
    main()
