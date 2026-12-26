"""Shared JSON state persistence and YouTube Data API v3 quota ledger (Pacific-Time reset)."""

import datetime
import json
import os
from zoneinfo import ZoneInfo
import config

PT_TZ = ZoneInfo("America/Los_Angeles")

# June 2026 granular YouTube Data API v3 default buckets per Google Cloud project
QUOTA_LIMITS = {
    "video_insert": 100,
    "search_list": 100,
    "general_units": 10000,
}


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _today_pt() -> str:
    return datetime.datetime.now(PT_TZ).strftime("%Y-%m-%d")


def load_quota_state() -> dict:
    today = _today_pt()
    data = load_json(config.QUOTA_STATE_FILE, {})
    if not isinstance(data, dict) or data.get("pt_date") != today:
        data = {
            "pt_date": today,
            "video_insert": 0,
            "search_list": 0,
            "general_units": 0,
            "updated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    return data


def record_quota_spend(bucket: str, amount: int = 1) -> dict:
    state = load_quota_state()
    state[bucket] = int(state.get(bucket, 0)) + max(0, int(amount))
    state["updated_at_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    save_json(config.QUOTA_STATE_FILE, state)
    return state


def can_spend_quota(bucket: str, amount: int = 1, safety_margin: int = 0) -> bool:
    state = load_quota_state()
    limit = QUOTA_LIMITS.get(bucket, 10000)
    return (int(state.get(bucket, 0)) + int(amount) + int(safety_margin)) <= limit


def format_quota_summary() -> str:
    s = load_quota_state()
    return (
        f"uploads {s.get('video_insert', 0)}/{QUOTA_LIMITS['video_insert']}, "
        f"units {s.get('general_units', 0)}/{QUOTA_LIMITS['general_units']} (PT {s.get('pt_date')})"
    )


def update_pipeline_status(stage: str, payload: dict):
    data = load_json(config.PIPELINE_STATUS_FILE, {})
    if not isinstance(data, dict):
        data = {}
    payload = dict(payload)
    payload["updated_at_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data[stage] = payload
    save_json(config.PIPELINE_STATUS_FILE, data)


def load_pending_post_publish() -> list:
    data = load_json(config.PENDING_POST_PUBLISH_FILE, [])
    return data if isinstance(data, list) else []


def save_pending_post_publish(items: list):
    save_json(config.PENDING_POST_PUBLISH_FILE, items[-30:])


def enqueue_pending_post_publish(entry: dict):
    """Add or update a video's pending thumbnail/playlist/comment tasks (deduped by video_id)."""
    vid = str(entry.get("video_id") or "").strip()
    if not vid:
        return
    items = [it for it in load_pending_post_publish() if str(it.get("video_id") or "") != vid]
    items.append(entry)
    save_pending_post_publish(items)

