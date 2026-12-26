"""Stage 3: CortexLabYT Growth Brain, Title Retester, Safe Comment Responder & Telegram Daily Digest."""

import datetime
import glob
import html
import os
import re
import statistics
from typing import Optional
import requests

import config
import engine_facts
import llm_router
import state_store

YT_API_BASE = "https://www.googleapis.com/youtube/v3"

_PROMPT_LEAK_MARKERS = (
    "underperforming_video",
    "pinned_comment",
    "pinned comment",
    "title_guidance",
    "diagnosis_ar",
    "community_poll",
    "community_post",
    "rescue_title",
    "suggested_replies",
    "return only",
    "valid json",
    "max 130",
    "max 140",
)

_BORING_TITLE_PHRASES = (
    "coded from scratch",
    "reflection law",
    "in python",
    "tutorial",
    "equation",
    "formula",
    "algorithm",
    "phase snaps",
)

_SPAM_COMMENT_PATTERNS = re.compile(
    r"(https?://|www\.|t\.me/|whatsapp|telegram|crypto|forex|sub4sub|check my channel|free money|dm me)",
    re.I,
)


def _parse_iso_dt(iso_str: str):
    if not iso_str:
        return None
    try:
        return datetime.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
    except Exception:
        return None


def _has_prompt_leak(text: str) -> bool:
    low = str(text or "").lower()
    return any(m in low for m in _PROMPT_LEAK_MARKERS)


def _is_clean_english(text: str, min_words: int = 3, max_len: int = 165) -> bool:
    s = str(text or "").strip()
    if (
        not s
        or len(s) > max_len
        or llm_router.has_arabic(s)
        or llm_router.has_cjk(s)
        or _has_prompt_leak(s)
    ):
        return False
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", s)
    return len(words) >= min_words


def _is_clean_arabic(text: str, min_len: int = 35, max_len: int = 520) -> bool:
    s = str(text or "").strip()
    return (
        len(s) >= min_len
        and len(s) <= max_len
        and llm_router.has_arabic(s)
        and not llm_router.has_cjk(s)
        and not _has_prompt_leak(s)
    )


def _build_oauth_youtube_client():
    """Return authenticated YouTube client if OAuth secrets exist, else None."""
    if not (
        config.YOUTUBE_CLIENT_ID
        and config.YOUTUBE_CLIENT_SECRET
        and config.YOUTUBE_REFRESH_TOKEN
    ):
        return None
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials(
            token=None,
            refresh_token=config.YOUTUBE_REFRESH_TOKEN,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=config.YOUTUBE_CLIENT_ID,
            client_secret=config.YOUTUBE_CLIENT_SECRET,
        )
        creds.refresh(Request())
        return build("youtube", "v3", credentials=creds, cache_discovery=False)
    except Exception as exc:
        print(f"[Stage 3 OAuth] Optional OAuth client unavailable: {str(exc)[:120]}", flush=True)
        return None


# ==============================================================================
# 1. Fetch YouTube Data API v3 stats and comments
# ==============================================================================
def fetch_youtube_channel_data(api_key: str, handle: str) -> dict:
    if not api_key:
        return {"error": "YOUTUBE_API_KEY is missing."}

    clean_handle = str(handle or "").strip().lstrip("@")
    channel_item = None

    for h_try in (clean_handle, f"@{clean_handle}"):
        try:
            r = requests.get(
                f"{YT_API_BASE}/channels",
                params={"part": "snippet,statistics,contentDetails", "forHandle": h_try, "key": api_key},
                timeout=20,
            )
            state_store.record_quota_spend("general_units", 1)
            if r.status_code == 200:
                items = r.json().get("items") or []
                if items:
                    channel_item = items[0]
                    break
        except Exception as exc:
            return {"error": f"YouTube channel request failed: {str(exc)[:120]}"}

    if not channel_item:
        return {"error": f"Could not resolve YouTube channel for handle '@{clean_handle}'."}

    stats = channel_item.get("statistics", {})
    snippet = channel_item.get("snippet", {})
    uploads_id = (
        channel_item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads", "")
    )
    channel_info = {
        "channel_id": channel_item.get("id", ""),
        "title": snippet.get("title", clean_handle),
        "subscribers": int(stats.get("subscriberCount", 0) or 0),
        "total_views": int(stats.get("viewCount", 0) or 0),
        "video_count": int(stats.get("videoCount", 0) or 0),
    }

    videos = []
    if uploads_id:
        r_pl = requests.get(
            f"{YT_API_BASE}/playlistItems",
            params={"part": "snippet,contentDetails", "playlistId": uploads_id, "maxResults": 40, "key": api_key},
            timeout=20,
        )
        state_store.record_quota_spend("general_units", 1)
        pl_items = r_pl.json().get("items", []) if r_pl.status_code == 200 else []
        vid_ids = [
            it.get("contentDetails", {}).get("videoId")
            for it in pl_items
            if it.get("contentDetails", {}).get("videoId")
        ]
        if vid_ids:
            r_v = requests.get(
                f"{YT_API_BASE}/videos",
                params={"part": "snippet,statistics,contentDetails", "id": ",".join(vid_ids[:40]), "key": api_key},
                timeout=20,
            )
            state_store.record_quota_spend("general_units", 1)
            v_items = r_v.json().get("items", []) if r_v.status_code == 200 else []
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            for v in v_items:
                v_snip = v.get("snippet", {})
                v_stat = v.get("statistics", {})
                pub_str = v_snip.get("publishedAt", "")
                pub_dt = _parse_iso_dt(pub_str)
                age_h = max(0.1, (now_utc - pub_dt).total_seconds() / 3600.0) if pub_dt else 24.0
                views = int(v_stat.get("viewCount", 0) or 0)
                likes = int(v_stat.get("likeCount", 0) or 0)
                comments_cnt = int(v_stat.get("commentCount", 0) or 0)
                eng_rate = round(((likes + comments_cnt * 3) / float(max(1, views))) * 100.0, 2)
                videos.append({
                    "video_id": v.get("id", ""),
                    "url": f"https://youtube.com/shorts/{v.get('id', '')}",
                    "title": v_snip.get("title", ""),
                    "description": v_snip.get("description", ""),
                    "tags": v_snip.get("tags") or [],
                    "category_id": v_snip.get("categoryId", config.CHANNEL_CATEGORY_ID),
                    "published_at": pub_str,
                    "publish_hour_utc": pub_dt.hour if pub_dt else None,
                    "age_hours": round(age_h, 1),
                    "views": views,
                    "likes": likes,
                    "comments_count": comments_cnt,
                    "engagement_pct": eng_rate,
                })

    videos.sort(key=lambda x: x["age_hours"])

    recent_comments = []
    for v in videos[:6]:
        if v["comments_count"] <= 0:
            continue
        try:
            r_c = requests.get(
                f"{YT_API_BASE}/commentThreads",
                params={
                    "part": "snippet",
                    "videoId": v["video_id"],
                    "maxResults": 6,
                    "order": "time",
                    "textFormat": "plainText",
                    "key": api_key,
                },
                timeout=15,
            )
            state_store.record_quota_spend("general_units", 1)
            if r_c.status_code != 200:
                continue
            for th in r_c.json().get("items", []):
                top_wrap = th.get("snippet", {}).get("topLevelComment", {})
                comment_id = str(top_wrap.get("id") or "")
                top = top_wrap.get("snippet", {})
                author = str(top.get("authorDisplayName") or "Viewer")
                text = str(top.get("textDisplay") or "").strip()
                reply_count = int(th.get("snippet", {}).get("totalReplyCount", 0) or 0)
                if clean_handle.lower() in author.lower() or not text or reply_count > 0:
                    continue
                if _SPAM_COMMENT_PATTERNS.search(text) or len(text) < 3:
                    continue
                recent_comments.append({
                    "comment_id": comment_id,
                    "video_id": v["video_id"],
                    "video_title": v["title"],
                    "video_url": v["url"],
                    "author": author[:35],
                    "text": text[:200],
                })
        except Exception:
            continue

    return {"channel": channel_info, "videos": videos, "recent_comments": recent_comments[:8]}


# ==============================================================================
# 2. Age-gated (48h+) performance analysis with Bayesian shrinkage
# ==============================================================================
def _bayesian_score(values: list, prior_median: float, prior_weight: float = 1.5) -> float:
    return (sum(values) + prior_weight * prior_median) / float(len(values) + prior_weight)


def analyze_performance_and_health(yt_data: dict, history: list, spec: dict) -> dict:
    valid_engines = {e["id"]: e for e in spec.get("engines", []) if e.get("id")}
    valid_palettes = {p["id"] for p in spec.get("palettes", []) if p.get("id")}
    videos = yt_data.get("videos", [])

    enriched = []
    for v in videos:
        best_h, best_sim = None, 0.0
        for h in history:
            sim = llm_router.jaccard_similarity(v["title"], h.get("title", ""))
            if sim > best_sim:
                best_sim, best_h = sim, h
        matched = best_h if best_sim >= 0.50 else {}
        enriched.append({
            **v,
            "engine_id": matched.get("engine_id", "unknown"),
            "variant": matched.get("variant", ""),
            "palette_id": matched.get("palette_id", ""),
            "instrument": matched.get("instrument", ""),
        })

    # Ranking strictly uses mature videos (age_hours >= 48) to stop false demotions
    mature = [v for v in enriched if v["age_hours"] >= 48.0]
    all_views = [v["views"] for v in enriched]
    mature_views = [v["views"] for v in mature]
    median_views = statistics.median(mature_views) if mature_views else (statistics.median(all_views) if all_views else 0.0)
    avg_views = round(sum(all_views) / float(len(all_views)), 1) if all_views else 0.0

    ch = yt_data.get("channel", {})
    total_views = max(1, int(ch.get("total_views", 0) or sum(all_views) or 1))
    subs = int(ch.get("subscribers", 0) or 0)
    sub_conv_pct = round((subs / float(total_views)) * 100.0, 3)

    engine_perf, palette_perf, hour_perf = {}, {}, {}
    for v in mature:
        eid = v["engine_id"]
        if eid in valid_engines:
            engine_perf.setdefault(eid, []).append(v["views"])
        pid = v["palette_id"]
        if pid in valid_palettes:
            palette_perf.setdefault(pid, []).append(v["views"])
        hr = v.get("publish_hour_utc")
        if hr is not None:
            hour_perf.setdefault(hr, []).append(v["views"])

    engine_ranking = sorted(
        [
            {
                "engine_id": k,
                "avg_views": round(sum(vs) / len(vs), 1),
                "score": round(_bayesian_score(vs, median_views), 1),
                "count": len(vs),
            }
            for k, vs in engine_perf.items()
        ],
        key=lambda x: x["score"],
        reverse=True,
    )
    palette_ranking = sorted(
        [
            {
                "palette_id": k,
                "avg_views": round(sum(vs) / len(vs), 1),
                "score": round(_bayesian_score(vs, median_views), 1),
                "count": len(vs),
            }
            for k, vs in palette_perf.items()
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    boosted_engines = [
        e["engine_id"]
        for e in engine_ranking
        if e["score"] >= max(250.0, median_views * 0.95)
    ][:3]

    # Require >= 2 mature videos before placing an engine on watch list
    watch_engines = [
        e["engine_id"]
        for e in engine_ranking
        if e["count"] >= 2 and e["avg_views"] < max(150.0, median_views * 0.40)
    ][:4]

    boosted_palettes = [
        p["palette_id"]
        for p in palette_ranking
        if p["score"] >= max(250.0, median_views * 0.95)
    ][:3]

    retest_state = state_store.load_json(config.RETEST_STATE_FILE, {})
    retested_ids = set(retest_state.keys()) if isinstance(retest_state, dict) else set()

    top_videos = sorted(enriched, key=lambda x: x["views"], reverse=True)[:3]
    underperforming = [
        v for v in mature
        if v["views"] < max(120, int(median_views * 0.35)) and v["video_id"] not in retested_ids
    ][:3]

    queued_mp4s = sorted(glob.glob(os.path.join(config.QUEUE_DIR, "*.mp4"))) if os.path.isdir(config.QUEUE_DIR) else []
    queue_count = len(queued_mp4s)
    alerts = []

    hours_since_last_publish = round(enriched[0]["age_hours"], 1) if enriched else None
    published_last_24h = sum(1 for v in enriched if v["age_hours"] <= 24.0)
    recent_stalled_streak = sum(1 for v in enriched[:3] if v["views"] < 100 and v["age_hours"] >= 18.0)
    cooldown_recommended = (published_last_24h >= 2) or (recent_stalled_streak >= 3)

    if yt_data.get("error"):
        alerts.append(f"تعذر قراءة بيانات YouTube API: {yt_data['error']}")
    if published_last_24h >= 2:
        alerts.append(f"تكدّس نشر ({published_last_24h} فيديوهات خلال 24 ساعة) — التزم بفيديو واحد يومياً.")
    elif recent_stalled_streak >= 3:
        alerts.append("توقف آخر 3 فيديوهات دون 100 مشاهدة — نُبقيها ولا نحذفها؛ إعادة اختبار العنوان فقط.")
    if queue_count == 0:
        alerts.append("الطابور Ready_To_Publish فارغ — راجع Stage 1.")
    elif queue_count >= 4:
        alerts.append(f"تراكم الطابور ({queue_count} فيديوهات) — راجع Stage 2.")
    if enriched and hours_since_last_publish is not None and hours_since_last_publish > 54.0:
        alerts.append(f"مرّ {int(hours_since_last_publish)} ساعة منذ آخر فيديو منشور.")
    if sub_conv_pct < 0.25 and len(enriched) >= 10:
        alerts.append(f"تحويل الاشتراك منخفض ({sub_conv_pct}%) — أضف CTA سلسلي وتنويع صوتي/بصري.")

    best_hour_utc = None
    if hour_perf:
        best_hour_utc = max(
            hour_perf.items(),
            key=lambda kv: _bayesian_score(kv[1], median_views, prior_weight=2.0),
        )[0]

    return {
        "enriched_videos": enriched,
        "mature_count": len(mature),
        "median_views": round(median_views, 1),
        "avg_views": avg_views,
        "sub_conversion_pct": sub_conv_pct,
        "engine_ranking": engine_ranking,
        "palette_ranking": palette_ranking,
        "boosted_engines": boosted_engines,
        "watch_engines": watch_engines,
        "boosted_palettes": boosted_palettes,
        "top_videos": top_videos,
        "underperforming": underperforming,
        "best_hour_utc": best_hour_utc,
        "hours_since_last_publish": hours_since_last_publish,
        "published_last_24h": published_last_24h,
        "cooldown_recommended": cooldown_recommended,
        "queue_count": queue_count,
        "alerts": alerts,
        "health_ok": len(alerts) == 0,
    }


# ==============================================================================
# 3. Coaching, Community Post draft & Title Retest via multi-provider LLM router
# ==============================================================================
def _build_local_fallback(analysis: dict, comments: list) -> dict:
    day_idx = datetime.datetime.now(datetime.timezone.utc).toordinal()
    top_v = analysis["top_videos"][0] if analysis["top_videos"] else None
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None

    diag = (
        f"متوسط القناة {analysis['avg_views']} مشاهدة (وسيط الفيديوهات الناضجة ≥48س: {analysis['median_views']}) "
        f"ومعدل التحويل لاشتراك {analysis['sub_conversion_pct']}%. "
        + (f"الأقوى حالياً: '{top_v['title']}' بـ {top_v['views']:,} مشاهدة. " if top_v else "")
        + "السياسة المعتمدة: عدم حذف أي فيديو صفري بل إعادة اختبار العنوان مرة واحدة فقط بعد 48 ساعة."
    )

    rescue_title = ""
    if under_v:
        facts = engine_facts.get_engine_facts(under_v.get("engine_id", ""), under_v.get("variant", ""))
        rescue_title = f"{facts['primary_number']} {facts['primary_unit']}. Watch the hidden pattern."[:52]

    replies = []
    for c in comments[: config.MAX_AUTO_REPLIES_PER_RUN]:
        vid_match = next((v for v in analysis["enriched_videos"] if v["video_id"] == c["video_id"]), {})
        facts = engine_facts.get_engine_facts(vid_match.get("engine_id", ""), vid_match.get("variant", ""))
        replies.append({
            **c,
            "reply_en": llm_router.smart_truncate(
                f"Great catch! {facts['physics_explainer']} Which variation should we test next?",
                155,
            ),
        })

    poll_bank = [
        {
            "post_text_en": "Which physics simulation should CortexLab render next at 60fps?",
            "question_en": "Vote for our next 60fps simulation:",
            "options_en": [
                "1,000 Light Rays in a Mirror",
                "60 Chaos Double Pendulums",
                "397 Harmonic Lattice Spheres",
                "24 Orbit Constellation Web",
            ],
        },
        {
            "post_text_en": "Fun fact: a tiny 0.0002-degree offset splits 60 double pendulums into total chaos in seconds. What next?",
            "question_en": "Which visual style feels most mesmerizing?",
            "options_en": [
                "Seamless Harmonic Loops",
                "Order Exploding Into Chaos",
                "Optical Light Caustics",
                "Growing Orb Resonance",
            ],
        },
    ]

    return {
        "ai_source": "local_fallback",
        "diagnosis_ar": diag,
        "title_guidance_en": "Lead with exact simulation count and instant visual payoff under 38 chars; no jargon or repeated combos.",
        "pinned_comment_en": "At what exact second did the pattern lock in for you? Drop the timestamp below!",
        "community_post": poll_bank[day_idx % len(poll_bank)],
        "rescue_title_en": rescue_title,
        "suggested_replies": replies,
    }


def _validate_coaching_payload(parsed: dict, has_underperforming: bool) -> tuple:
    diag = str(parsed.get("diagnosis_ar") or "").strip()
    if not _is_clean_arabic(diag, min_len=35, max_len=520):
        return False, "diagnosis_ar failed Arabic/CJK/anti-leak check"
    if not _is_clean_english(str(parsed.get("title_guidance_en") or ""), min_words=4, max_len=165):
        return False, "title_guidance_en failed clean-English check"
    if not _is_clean_english(str(parsed.get("pinned_comment_en") or ""), min_words=5, max_len=165):
        return False, "pinned_comment_en failed clean-English check"

    poll = parsed.get("community_post")
    if not isinstance(poll, dict):
        return False, "community_post missing"
    opts = poll.get("options_en")
    if not _is_clean_english(str(poll.get("question_en") or ""), min_words=4, max_len=115) or not isinstance(opts, list) or len(opts) < 2:
        return False, "community_post invalid"
    for opt in opts[:4]:
        if not _is_clean_english(str(opt), min_words=2, max_len=55):
            return False, "community_post option invalid"

    if has_underperforming:
        rescue = str(parsed.get("rescue_title_en") or "").strip()
        if not _is_clean_english(rescue, min_words=3, max_len=58) or any(b in rescue.lower() for b in _BORING_TITLE_PHRASES):
            return False, "rescue_title_en failed quality check"
    return True, "ok"


def generate_growth_coaching(yt_data: dict, analysis: dict) -> dict:
    latest_v = analysis["enriched_videos"][0] if analysis["enriched_videos"] else None
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None
    comments = yt_data.get("recent_comments", [])[: config.MAX_AUTO_REPLIES_PER_RUN]
    fallback = _build_local_fallback(analysis, comments)

    under_facts = (
        engine_facts.get_engine_facts(under_v.get("engine_id", ""), under_v.get("variant", ""))
        if under_v
        else None
    )

    comment_ctx = []
    for c in comments:
        vid_m = next((v for v in analysis["enriched_videos"] if v["video_id"] == c["video_id"]), {})
        f = engine_facts.get_engine_facts(vid_m.get("engine_id", ""), vid_m.get("variant", ""))
        comment_ctx.append({
            "comment_id": c["comment_id"],
            "author": c["author"],
            "text": c["text"],
            "video_title": c["video_title"],
            "physics_fact": f["physics_explainer"],
        })

    compact_context = {
        "channel": yt_data.get("channel", {}),
        "mature_videos_count": analysis["mature_count"],
        "avg_views": analysis["avg_views"],
        "median_views_mature_48h": analysis["median_views"],
        "sub_conversion_pct": analysis["sub_conversion_pct"],
        "top_videos": [{"title": v["title"], "views": v["views"], "engine": v["engine_id"]} for v in analysis["top_videos"]],
        "latest_video": {"title": latest_v["title"], "views": latest_v["views"], "engine": latest_v["engine_id"]} if latest_v else None,
        "underperforming_video": (
            {
                "video_id": under_v["video_id"],
                "title": under_v["title"],
                "views": under_v["views"],
                "age_hours": under_v["age_hours"],
                "engine": under_v["engine_id"],
                "verified_facts": under_facts["summary"],
            }
            if under_v
            else None
        ),
        "engine_ranking_mature_48h": analysis["engine_ranking"][:6],
        "comments_to_reply": comment_ctx,
    }

    system_msg = (
        "You are a senior YouTube Shorts Growth Strategist for CortexLab (@CortexLabYT), "
        "a physics and mathematics visual simulation channel.\n"
        "Respond ONLY with ONE valid JSON object (no markdown, no CJK characters).\n"
        "Rules:\n"
        "- diagnosis_ar: 2 concise, grammatically accurate Arabic sentences (under 420 chars) summarizing mature 48h+ performance, subscriber conversion, and what Stage 1 should adjust.\n"
        "- title_guidance_en: 1 concise English rule (under 140 chars) for punchy visual titles with real numbers.\n"
        "- pinned_comment_en: 1 short natural English question (under 135 chars) tailored to latest_video.\n"
        "- community_post: {post_text_en, question_en, options_en (array of 4 short choices)} ready for YouTube Posts tab.\n"
        "- rescue_title_en: if underperforming_video is present, 1 crisp English Shorts title (under 50 chars) using ONLY its verified_facts numbers; else empty string.\n"
        "- suggested_replies: array of {comment_id, reply_en} answering each comment naturally with real physics context (under 140 chars, warm, zero spam or links)."
    )
    import json
    user_msg = "Analyze this CortexLabYT snapshot and return the JSON object:\n" + json.dumps(compact_context, ensure_ascii=False)

    parsed, source = llm_router.call_json_llm(
        system_msg=system_msg,
        user_msg=user_msg,
        task="analytics_ar",
        temperature=0.55,
        max_tokens=950,
        timeout=30,
        validator=lambda p: _validate_coaching_payload(p, has_underperforming=bool(under_v)),
    )
    if not parsed:
        return fallback

    out = dict(fallback)
    out["ai_source"] = source
    out["diagnosis_ar"] = llm_router.smart_truncate(str(parsed["diagnosis_ar"]), 480)
    out["title_guidance_en"] = llm_router.clean_ascii(str(parsed["title_guidance_en"]), 160)
    out["pinned_comment_en"] = llm_router.clean_ascii(str(parsed["pinned_comment_en"]), 160)

    cp = parsed["community_post"]
    out["community_post"] = {
        "post_text_en": llm_router.clean_ascii(str(cp.get("post_text_en") or cp.get("question_en")), 220),
        "question_en": llm_router.clean_ascii(str(cp["question_en"]), 110),
        "options_en": [llm_router.clean_ascii(str(x), 52) for x in cp["options_en"][:4]],
    }
    if under_v:
        out["rescue_title_en"] = llm_router.clean_ascii(str(parsed.get("rescue_title_en") or ""), 56)

    raw_reps = parsed.get("suggested_replies")
    if isinstance(raw_reps, list) and comments:
        by_id = {c["comment_id"]: c for c in comments}
        cleaned = []
        for rep in raw_reps[: config.MAX_AUTO_REPLIES_PER_RUN]:
            if not isinstance(rep, dict):
                continue
            cid = str(rep.get("comment_id") or "")
            r_en = str(rep.get("reply_en") or "").strip()
            if cid in by_id and _is_clean_english(r_en, min_words=4, max_len=155) and not _SPAM_COMMENT_PATTERNS.search(r_en):
                cleaned.append({**by_id[cid], "reply_en": llm_router.clean_ascii(r_en, 155)})
        if cleaned:
            out["suggested_replies"] = cleaned

    return out


# ==============================================================================
# 4. Safe rate-limited comment replies & optional one-time title retest
# ==============================================================================
def execute_safe_comment_replies(youtube, replies: list) -> dict:
    """Reply safely (dedup + rate limit <= 3/run + opt-in AUTO_REPLY_COMMENTS flag)."""
    replied_store = state_store.load_json(config.REPLIED_COMMENTS_FILE, {})
    if not isinstance(replied_store, dict):
        replied_store = {}

    fresh = [r for r in replies if r.get("comment_id") and r["comment_id"] not in replied_store]
    fresh = fresh[: config.MAX_AUTO_REPLIES_PER_RUN]
    result = {"drafted": len(fresh), "posted": 0, "skipped_mode": "draft_only"}

    if not fresh:
        return result
    if not config.AUTO_REPLY_COMMENTS or youtube is None:
        return result

    result["skipped_mode"] = "auto_live"
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for rep in fresh:
        if not state_store.can_spend_quota("general_units", 50, safety_margin=500):
            break
        try:
            youtube.comments().insert(
                part="snippet",
                body={
                    "snippet": {
                        "parentId": rep["comment_id"],
                        "textOriginal": rep["reply_en"][:250],
                    }
                },
            ).execute()
            state_store.record_quota_spend("general_units", 50)
            replied_store[rep["comment_id"]] = {"replied_at": now_iso, "video_id": rep.get("video_id", "")}
            result["posted"] += 1
        except Exception as exc:
            print(f"[Stage 3 Replies] Non-fatal reply error: {str(exc)[:120]}", flush=True)

    state_store.save_json(config.REPLIED_COMMENTS_FILE, replied_store)
    return result


def execute_safe_title_retest(youtube, under_v: Optional[dict], new_title: str) -> dict:
    """One-time title retest for mature stalled videos (never auto-deletes any video)."""
    if not under_v or not new_title:
        return {"status": "none"}

    retest_store = state_store.load_json(config.RETEST_STATE_FILE, {})
    if not isinstance(retest_store, dict):
        retest_store = {}
    vid_id = under_v["video_id"]
    if vid_id in retest_store:
        return {"status": "already_retested", "video_id": vid_id}

    clean_new = llm_router.clean_ascii(new_title, 56)
    if not clean_new or llm_router.normalize_for_dedup(clean_new) == llm_router.normalize_for_dedup(under_v["title"]):
        return {"status": "unchanged"}

    if not config.AUTO_RETEST_TITLES or youtube is None:
        return {
            "status": "draft_ready",
            "video_id": vid_id,
            "old_title": under_v["title"],
            "new_title": clean_new,
        }

    if not state_store.can_spend_quota("general_units", 50, safety_margin=500):
        return {"status": "skipped_quota", "video_id": vid_id}

    try:
        youtube.videos().update(
            part="snippet",
            body={
                "id": vid_id,
                "snippet": {
                    "title": clean_new,
                    "description": under_v.get("description", ""),
                    "tags": under_v.get("tags") or [],
                    "categoryId": under_v.get("category_id", config.CHANNEL_CATEGORY_ID),
                },
            },
        ).execute()
        state_store.record_quota_spend("general_units", 50)
        retest_store[vid_id] = {
            "retested_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "old_title": under_v["title"],
            "new_title": clean_new,
            "views_before": under_v["views"],
        }
        state_store.save_json(config.RETEST_STATE_FILE, retest_store)
        return {"status": "applied", "video_id": vid_id, "old_title": under_v["title"], "new_title": clean_new}
    except Exception as exc:
        return {"status": "failed", "video_id": vid_id, "error": str(exc)[:140]}


# ==============================================================================
# 5. Strategy persistence, report & concise Telegram Daily Digest
# ==============================================================================
def save_strategy_and_report(yt_data: dict, analysis: dict, coaching: dict, retest_res: dict, reply_res: dict):
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    strategy = {
        "updated_at_utc": now_iso,
        "ai_source": coaching.get("ai_source", "local_fallback"),
        "ypp_diversity_guard": True,
        "auto_delete_zero_view_videos": config.AUTO_DELETE_ZERO_VIEW_VIDEOS,
        "boosted_engines": analysis["boosted_engines"],
        "watch_engines": analysis["watch_engines"],
        "boosted_palettes": analysis["boosted_palettes"],
        "best_hour_utc": analysis["best_hour_utc"],
        "hours_since_last_publish": analysis["hours_since_last_publish"],
        "published_last_24h": analysis["published_last_24h"],
        "cooldown_recommended": analysis["cooldown_recommended"],
        "title_guidance": coaching["title_guidance_en"],
        "channel_snapshot": yt_data.get("channel", {}),
        "avg_views": analysis["avg_views"],
        "median_views": analysis["median_views"],
        "mature_count_48h": analysis["mature_count"],
        "sub_conversion_pct": analysis["sub_conversion_pct"],
        "queue_count": analysis["queue_count"],
        "alerts": analysis["alerts"],
    }
    state_store.save_json(config.STRATEGY_FILE, strategy)

    ch = yt_data.get("channel", {})
    cp = coaching["community_post"]
    lines = [
        f"# CortexLab Growth Brain Report ({now_iso})",
        f"- AI Source: {coaching.get('ai_source', 'local_fallback')}",
        f"- Subscribers: {ch.get('subscribers', 0)} ({analysis['sub_conversion_pct']}%) | Views: {ch.get('total_views', 0)} | Videos: {ch.get('video_count', 0)}",
        f"- Mature (≥48h): {analysis['mature_count']} | Avg: {analysis['avg_views']} | Median(48h+): {analysis['median_views']}",
        f"- Best Hour UTC: {analysis['best_hour_utc']} | Queue: {analysis['queue_count']} | Quota: {state_store.format_quota_summary()}",
        f"- Auto-Delete Zero-View: DISABLED (keep & retest once after 48h)",
        f"- Title Retest: {retest_res.get('status')} | Replies: {reply_res.get('posted')}/{reply_res.get('drafted')} ({reply_res.get('skipped_mode')})",
        f"- Boosted Engines: {analysis['boosted_engines']} | Watch Engines: {analysis['watch_engines']}",
        f"- Alerts: {analysis['alerts'] or 'None'}",
        "",
        "## Diagnosis",
        coaching["diagnosis_ar"],
        "",
        "## Title Guidance for Stage 1",
        coaching["title_guidance_en"],
        "",
        "## Ready First Comment",
        coaching["pinned_comment_en"],
        "",
        "## Community Post Draft (YouTube Posts tab — manual post; API has no poll endpoint)",
        cp.get("post_text_en", ""),
        cp["question_en"],
    ] + [f"- {opt}" for opt in cp["options_en"]]

    with open(config.REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _esc(text: str) -> str:
    return html.escape(str(text or ""), quote=False)


def build_telegram_digest(yt_data: dict, analysis: dict, coaching: dict, retest_res: dict, reply_res: dict) -> list:
    ch = yt_data.get("channel", {})
    pstat = state_store.load_json(config.PIPELINE_STATUS_FILE, {})
    s1 = pstat.get("stage1", {}) if isinstance(pstat, dict) else {}
    s2 = pstat.get("stage2", {}) if isinstance(pstat, dict) else {}
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")

    s1_line = f"{s1.get('status', 'n/a')} (produced: {s1.get('produced', 0)}, queue: {analysis['queue_count']})"
    s2_line = f"{s2.get('status', 'n/a')} (uploaded: {s2.get('uploaded', 0)}"
    if s2.get("video_id"):
        s2_line += f", id: {s2['video_id']}"
    s2_line += ")"

    all_errors = list(analysis["alerts"])
    all_errors.extend(s1.get("errors") or [])
    all_errors.extend(s2.get("errors") or [])

    best_hr_lbl = f"{analysis['best_hour_utc']:02d}:00" if isinstance(analysis.get("best_hour_utc"), int) else "n/a"

    parts = [
        f"🧠 <b>CortexLabYT Daily Digest</b> ({today})",
        f"📊 {ch.get('subscribers', 0)} subs ({analysis['sub_conversion_pct']}%) | {ch.get('total_views', 0):,} views | {ch.get('video_count', 0)} vids",
        f"📈 Median(48h+): {analysis['median_views']} | Best UTC: {best_hr_lbl} | AI: <code>{_esc(coaching['ai_source'])}</code>",
        f"🏭 <b>Stage 1:</b> {_esc(s1_line)}",
        f"🚀 <b>Stage 2:</b> {_esc(s2_line)}",
        f"🔋 <b>Quota:</b> {_esc(state_store.format_quota_summary())}",
        f"💬 <b>Replies:</b> {reply_res.get('posted', 0)} posted / {reply_res.get('drafted', 0)} drafted ({reply_res.get('skipped_mode')})",
    ]

    if retest_res.get("status") in ("applied", "draft_ready"):
        lbl = "Retest Applied" if retest_res["status"] == "applied" else "Retest Draft"
        parts.append(f"🔁 <b>{lbl}:</b> <code>{_esc(retest_res.get('new_title', ''))}</code>")

    if all_errors:
        parts.append("⚠️ <b>Alerts/Errors:</b> " + _esc(" | ".join(str(e)[:90] for e in all_errors[:3])))
    else:
        parts.append("✅ <b>Health:</b> All clear (0 errors)")

    parts.append(f"\n🎯 {_esc(coaching['diagnosis_ar'])}")
    parts.append(f"\n📌 <b>First Comment:</b> <code>{_esc(coaching['pinned_comment_en'])}</code>")

    cp = coaching["community_post"]
    opts = "\n".join(f"{i+1}) {o}" for i, o in enumerate(cp["options_en"]))
    parts.append(f"\n📣 <b>Community Post Draft:</b>\n<code>{_esc(cp['question_en'])}\n{_esc(opts)}</code>")

    full_text = "\n".join(parts)
    return [full_text[i : i + 3800] for i in range(0, len(full_text), 3800)] or [full_text]


def send_telegram_report(messages: list):
    token, chat_id = config.TELEGRAM_BOT_TOKEN, config.TELEGRAM_CHAT_ID
    if not token or not chat_id:
        print("[Stage 3 Telegram] Credentials missing; skipping send.", flush=True)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for idx, msg in enumerate(messages, 1):
        try:
            r = requests.post(
                url,
                json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=20,
            )
            if r.status_code == 200:
                print(f"[Stage 3 Telegram] Sent digest {idx}/{len(messages)}.", flush=True)
            else:
                print(f"[Stage 3 Telegram] HTTP {r.status_code}: {r.text[:160]}", flush=True)
        except Exception as exc:
            print(f"[Stage 3 Telegram] Send error: {str(exc)[:120]}", flush=True)


def main():
    print("=== Stage 3: CortexLab Growth Brain v2 Starting ===", flush=True)
    spec = state_store.load_json(config.SPEC_FILE, {})
    history = state_store.load_json(config.HISTORY_FILE, [])
    if not isinstance(history, list):
        history = []

    handle = str(spec.get("channel_handle") or config.CHANNEL_HANDLE)
    yt_data = fetch_youtube_channel_data(config.YOUTUBE_API_KEY, handle)
    analysis = analyze_performance_and_health(yt_data, history, spec)
    coaching = generate_growth_coaching(yt_data, analysis)

    youtube_oauth = _build_oauth_youtube_client() if (config.AUTO_REPLY_COMMENTS or config.AUTO_RETEST_TITLES) else None
    reply_res = execute_safe_comment_replies(youtube_oauth, coaching.get("suggested_replies", []))
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None
    retest_res = execute_safe_title_retest(youtube_oauth, under_v, coaching.get("rescue_title_en", ""))

    save_strategy_and_report(yt_data, analysis, coaching, retest_res, reply_res)
    state_store.update_pipeline_status(
        "stage3",
        {
            "status": "ok" if analysis["health_ok"] else "warn",
            "ai_source": coaching.get("ai_source"),
            "alerts_count": len(analysis["alerts"]),
            "replies": reply_res,
            "retest": retest_res.get("status"),
        },
    )
    send_telegram_report(build_telegram_digest(yt_data, analysis, coaching, retest_res, reply_res))
    print("=== Stage 3 Completed Successfully ===", flush=True)


if __name__ == "__main__":
    main()
