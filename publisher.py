"""Direct resumable YouTube Data API v3 publisher for CortexLabYT.

Uses OAuth2 refresh-token credentials strictly from environment / GitHub Secrets:
- YOUTUBE_CLIENT_ID
- YOUTUBE_CLIENT_SECRET
- YOUTUBE_REFRESH_TOKEN

Features:
- Resumable videos.insert upload (June 2026 granular bucket: 100 uploads/day, 1 unit each)
- Scheduled publishing via status.publishAt (privacyStatus='private' until publishAt)
- Topic playlist assignment (auto-creates missing playlist within quota)
- Optional first top-level comment via commentThreads.insert (note: pinning requires Studio UI)
- Safe retry for transient 5xx/network errors; fails cleanly on quotaExceeded/uploadLimitExceeded
- Records upload outcome into pipeline_status.json and quota_state.json for Stage 3 digest
"""

import datetime
import glob
import json
import os
import random
import sys
import time
from typing import Optional, Tuple

import config
import engine_facts
import state_store

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}


def build_youtube_oauth_client():
    """Build authenticated YouTube Data API v3 client from OAuth2 refresh token."""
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
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def _check_local_mp4_ftyp(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 200_000:
        return False
    with open(video_path, "rb") as f:
        head = f.read(32)
    return len(head) >= 12 and b"ftyp" in head


def _resolve_publish_at_utc(preferred_iso: str = "") -> Optional[str]:
    """Return RFC3339 future timestamp if >= 20 min ahead, else None (immediate public)."""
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


def _load_oldest_queued_item() -> Tuple[Optional[str], Optional[str], Optional[dict]]:
    if not os.path.isdir(config.QUEUE_DIR):
        return None, None, None
    mp4_files = sorted(glob.glob(os.path.join(config.QUEUE_DIR, "*.mp4")))
    if not mp4_files:
        return None, None, None

    video_path = mp4_files[0]
    meta_path = os.path.splitext(video_path)[0] + ".json"
    metadata = state_store.load_json(meta_path, {}) if os.path.exists(meta_path) else {}

    title = str(metadata.get("title") or os.path.splitext(os.path.basename(video_path))[0]).strip()[:95]
    desc = str(metadata.get("description") or f"{title}\n\n#shorts #physics #maths #simulation").strip()[:4900]
    engine_id = str(metadata.get("engine_id") or "")
    playlist_title = str(metadata.get("playlist_title") or engine_facts.get_playlist_title(engine_id))
    tags = metadata.get("tags") or [
        t.lstrip("#") for t in engine_facts.get_hashtags(engine_id, limit=5) if t.lower() != "#shorts"
    ]
    if "shorts" not in [str(t).lower() for t in tags]:
        tags = ["shorts"] + list(tags)

    metadata["title"] = title
    metadata["description"] = desc
    metadata["playlist_title"] = playlist_title
    metadata["tags"] = [str(t)[:30] for t in tags[:10]]
    metadata["resolved_publish_utc"] = _resolve_publish_at_utc(metadata.get("optimal_publish_utc", ""))
    return video_path, meta_path, metadata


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
                print(f"[YouTube] Transient HTTP {err.resp.status}; retrying in {wait:.1f}s ({retry}/{max_retries})", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as exc:
            if retry < max_retries:
                retry += 1
                wait = min(30.0, (2 ** retry) + random.random())
                print(f"[YouTube] Transient upload error; retrying in {wait:.1f}s ({retry}/{max_retries}): {str(exc)[:100]}", flush=True)
                time.sleep(wait)
                continue
            raise

    state_store.record_quota_spend("video_insert", 1)
    return response


def _ensure_and_assign_playlist(youtube, video_id: str, playlist_title: str) -> str:
    """Assign uploaded video to its thematic Shorts playlist (creates playlist if missing)."""
    if not playlist_title or not state_store.can_spend_quota("general_units", 105, safety_margin=500):
        return ""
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
                        "description": f"Original 60fps physics & math simulations by {config.CHANNEL_HANDLE}.",
                        "defaultLanguage": config.CHANNEL_LANGUAGE,
                    },
                    "status": {"privacyStatus": "public"},
                },
            ).execute()
            state_store.record_quota_spend("general_units", 50)
            playlist_id = create_resp.get("id", "")

        if playlist_id:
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
            return playlist_title
    except Exception as exc:
        print(f"[YouTube] Playlist assignment skipped (non-fatal): {str(exc)[:140]}", flush=True)
    return ""


def _post_first_comment(youtube, video_id: str, text: str) -> bool:
    """Post a top-level discussion prompt (pinning itself must be done manually in YouTube Studio)."""
    if not text or not config.AUTO_PIN_FIRST_COMMENT:
        return False
    if not state_store.can_spend_quota("general_units", 50, safety_margin=500):
        return False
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
        return True
    except Exception as exc:
        print(f"[YouTube] First comment skipped (non-fatal): {str(exc)[:140]}", flush=True)
        return False


def _cleanup_published_files(video_path: str, meta_path: str):
    for p in (video_path, meta_path):
        if p and os.path.exists(p):
            os.remove(p)
            print(f"[Cleanup] Removed published file: {p}", flush=True)


def main():
    if config.PAUSE_PIPELINE:
        print("[Publisher] PAUSE_PIPELINE is enabled. Fast Early-Exit.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "paused", "uploaded": 0})
        sys.exit(0)

    if not (config.YOUTUBE_CLIENT_ID and config.YOUTUBE_CLIENT_SECRET and config.YOUTUBE_REFRESH_TOKEN):
        print("[Publisher] YouTube OAuth secrets are not fully configured. Skipping cleanly.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "skipped_missing_oauth", "uploaded": 0})
        sys.exit(0)

    video_path, meta_path, meta = _load_oldest_queued_item()
    if not video_path:
        print("[Publisher] Ready_To_Publish queue is empty. Fast Early-Exit.", flush=True)
        state_store.update_pipeline_status("stage2", {"status": "skipped_queue_empty", "uploaded": 0})
        sys.exit(0)

    if not _check_local_mp4_ftyp(video_path):
        err = f"Local video failed MP4 ftyp integrity check: {video_path}"
        state_store.update_pipeline_status("stage2", {"status": "failed", "uploaded": 0, "errors": [err]})
        raise RuntimeError(err)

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
        f"Title='{meta['title']}' | Schedule='{publish_at or 'immediate_public'}'",
        flush=True,
    )

    if config.DRY_RUN_PUBLISH:
        print("[Publisher] DRY_RUN_PUBLISH=true; validated payload and skipping remote upload.", flush=True)
        state_store.update_pipeline_status(
            "stage2",
            {
                "status": "dry_run",
                "uploaded": 0,
                "title": meta["title"],
                "publish_at_utc": publish_at or "immediate_public",
            },
        )
        return

    try:
        youtube = build_youtube_oauth_client()
        resp = _resumable_upload(youtube, video_path, body)
        video_id = str(resp.get("id") or "")
        if not video_id:
            raise RuntimeError(f"YouTube videos.insert returned no video ID: {resp}")

        video_url = f"https://youtube.com/shorts/{video_id}"
        playlist_name = _ensure_and_assign_playlist(youtube, video_id, meta.get("playlist_title", ""))
        comment_ok = False
        if not publish_at:
            comment_ok = _post_first_comment(youtube, video_id, str(meta.get("pinned_comment") or ""))

        _cleanup_published_files(video_path, meta_path)
        print(
            f"[Publisher] SUCCESS! Video ID={video_id} | URL={video_url} | "
            f"Playlist='{playlist_name or 'none'}' | FirstComment={comment_ok}",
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
                "playlist": playlist_name,
                "first_comment_posted": comment_ok,
                "size_mb": round(size_mb, 2),
                "errors": [],
            },
        )
    except Exception as exc:
        err_msg = str(exc)[:240]
        state_store.update_pipeline_status(
            "stage2",
            {
                "status": "failed",
                "uploaded": 0,
                "title": meta["title"],
                "errors": [err_msg],
            },
        )
        raise


if __name__ == "__main__":
    main()
