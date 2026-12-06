import datetime
import glob
import html
import json
import os
import re
import statistics
import requests

YT_API_BASE = "https://www.googleapis.com/youtube/v3"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_CHAT_URL = f"{GROQ_BASE_URL}/chat/completions"
GROQ_MODELS_URL = f"{GROQ_BASE_URL}/models"

SPEC_FILE = "channel_spec.json"
STRATEGY_FILE = "growth_strategy.json"
REPORT_FILE = "growth_report.md"
QUEUE_DIR = "Ready_To_Publish"


def _load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _find_history_path() -> str:
    for cand in ("history.json", "data/history.json", "logs/history.json"):
        if os.path.exists(cand):
            return cand
    return "history.json"


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _title_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb or na in nb or nb in na:
        return 1.0
    sa, sb = set(na.split()), set(nb.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _parse_iso_dt(iso_str: str):
    if not iso_str:
        return None
    try:
        return datetime.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
    except Exception:
        return None


# ==============================================================================
# 1. جلب بيانات القناة والفيديوهات والتعليقات عبر YouTube Data API v3 الرسمي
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
                params={
                    "part": "snippet,statistics,contentDetails",
                    "forHandle": h_try,
                    "key": api_key,
                },
                timeout=20,
            )
            if r.status_code == 200:
                items = r.json().get("items") or []
                if items:
                    channel_item = items[0]
                    break
        except Exception as e:
            return {"error": f"YouTube channel request failed: {str(e)[:120]}"}

    if not channel_item:
        return {"error": f"Could not resolve YouTube channel for handle '@{clean_handle}'."}

    stats = channel_item.get("statistics", {})
    snippet = channel_item.get("snippet", {})
    uploads_id = (
        channel_item.get("contentDetails", {})
        .get("relatedPlaylists", {})
        .get("uploads", "")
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
            params={
                "part": "snippet,contentDetails",
                "playlistId": uploads_id,
                "maxResults": 30,
                "key": api_key,
            },
            timeout=20,
        )
        pl_items = r_pl.json().get("items", []) if r_pl.status_code == 200 else []
        vid_ids = [
            it.get("contentDetails", {}).get("videoId")
            for it in pl_items
            if it.get("contentDetails", {}).get("videoId")
        ]

        if vid_ids:
            r_v = requests.get(
                f"{YT_API_BASE}/videos",
                params={
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(vid_ids[:30]),
                    "key": api_key,
                },
                timeout=20,
            )
            v_items = r_v.json().get("items", []) if r_v.status_code == 200 else []
            now_utc = datetime.datetime.now(datetime.timezone.utc)

            for v in v_items:
                v_snip = v.get("snippet", {})
                v_stat = v.get("statistics", {})
                pub_str = v_snip.get("publishedAt", "")
                pub_dt = _parse_iso_dt(pub_str)
                age_h = (
                    max(0.1, (now_utc - pub_dt).total_seconds() / 3600.0)
                    if pub_dt
                    else 24.0
                )
                views = int(v_stat.get("viewCount", 0) or 0)
                likes = int(v_stat.get("likeCount", 0) or 0)
                comments_cnt = int(v_stat.get("commentCount", 0) or 0)
                eng_rate = round(((likes + comments_cnt * 3) / float(max(1, views))) * 100.0, 2)

                videos.append({
                    "video_id": v.get("id", ""),
                    "url": f"https://youtube.com/shorts/{v.get('id', '')}",
                    "title": v_snip.get("title", ""),
                    "published_at": pub_str,
                    "publish_hour_utc": pub_dt.hour if pub_dt else None,
                    "age_hours": round(age_h, 1),
                    "views": views,
                    "likes": likes,
                    "comments_count": comments_cnt,
                    "engagement_pct": eng_rate,
                })

    recent_comments = []
    for v in videos[:4]:
        if v["comments_count"] <= 0:
            continue
        try:
            r_c = requests.get(
                f"{YT_API_BASE}/commentThreads",
                params={
                    "part": "snippet",
                    "videoId": v["video_id"],
                    "maxResults": 4,
                    "order": "time",
                    "textFormat": "plainText",
                    "key": api_key,
                },
                timeout=15,
            )
            if r_c.status_code != 200:
                continue
            for th in r_c.json().get("items", []):
                top = th.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                author = top.get("authorDisplayName", "Viewer")
                text = str(top.get("textDisplay", "")).strip()
                if clean_handle.lower() in author.lower() or not text:
                    continue
                recent_comments.append({
                    "video_title": v["title"],
                    "video_url": v["url"],
                    "author": author[:35],
                    "text": text[:200],
                })
        except Exception:
            continue

    return {
        "channel": channel_info,
        "videos": videos,
        "recent_comments": recent_comments[:6],
    }


# ==============================================================================
# 2. التحليل العلمي وربط الفيديوهات بذاكرة المحركات + فحص الأعطال (Watchdog)
# ==============================================================================
def analyze_performance_and_health(yt_data: dict, history: list, spec: dict) -> dict:
    valid_engines = {e["id"]: e for e in spec.get("engines", []) if e.get("id")}
    valid_palettes = {p["id"] for p in spec.get("palettes", []) if p.get("id")}
    videos = yt_data.get("videos", [])

    enriched = []
    for v in videos:
        best_h = None
        best_sim = 0.0
        for h in history:
            sim = _title_similarity(v["title"], h.get("title", ""))
            if sim > best_sim:
                best_sim = sim
                best_h = h
        matched = best_h if best_sim >= 0.55 else {}
        enriched.append({
            **v,
            "engine_id": matched.get("engine_id", "unknown"),
            "variant": matched.get("variant", ""),
            "palette_id": matched.get("palette_id", ""),
            "instrument": matched.get("instrument", ""),
        })

    views_list = [v["views"] for v in enriched]
    median_views = statistics.median(views_list) if views_list else 0.0
    avg_views = round(sum(views_list) / float(len(views_list)), 1) if views_list else 0.0

    engine_perf = {}
    palette_perf = {}
    hour_perf = {}

    for v in enriched:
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
            {"engine_id": k, "avg_views": round(sum(vs) / len(vs), 1), "count": len(vs)}
            for k, vs in engine_perf.items()
        ],
        key=lambda x: x["avg_views"],
        reverse=True,
    )

    palette_ranking = sorted(
        [
            {"palette_id": k, "avg_views": round(sum(vs) / len(vs), 1), "count": len(vs)}
            for k, vs in palette_perf.items()
        ],
        key=lambda x: x["avg_views"],
        reverse=True,
    )

    boosted_engines = [
        e["engine_id"]
        for e in engine_ranking
        if e["avg_views"] >= max(200.0, median_views * 0.9)
    ][:3]

    watch_engines = [
        e["engine_id"]
        for e in engine_ranking
        if e["avg_views"] < max(120.0, median_views * 0.35)
    ][:3]

    boosted_palettes = [
        p["palette_id"]
        for p in palette_ranking
        if p["avg_views"] >= max(200.0, median_views * 0.9)
    ][:3]

    top_videos = sorted(enriched, key=lambda x: x["views"], reverse=True)[:3]
    underperforming = [
        v for v in enriched
        if v["age_hours"] >= 36.0 and v["views"] < max(150, int(median_views * 0.35))
    ][:2]

    queued_mp4s = sorted(glob.glob(os.path.join(QUEUE_DIR, "*.mp4"))) if os.path.isdir(QUEUE_DIR) else []
    queue_count = len(queued_mp4s)
    alerts = []

    if yt_data.get("error"):
        alerts.append(f"تعذر قراءة بيانات يوتيوب: {yt_data['error']}")
    if queue_count == 0:
        alerts.append("مجلد Ready_To_Publish فارغ حالياً — راجع سجل Stage 1 للتأكد من عدم تعثر الإنتاج.")
    elif queue_count >= 3:
        alerts.append(f"مجلد Ready_To_Publish ممتلئ ({queue_count} فيديوهات) — راجع سجل Stage 2 للتأكد من سحب Buffer.")

    if enriched:
        newest_age = min(v["age_hours"] for v in enriched)
        if newest_age > 54.0:
            alerts.append(f"مرّ {int(newest_age)} ساعة منذ آخر فيديو منشور على يوتيوب — تحقق من جدولة Stage 2 وBuffer.")
    elif not yt_data.get("error"):
        alerts.append("لم يتم العثور على فيديوهات منشورة على القناة بعد.")

    best_hour_utc = None
    if hour_perf:
        best_hour_utc = max(hour_perf.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[0]

    return {
        "enriched_videos": enriched,
        "median_views": round(median_views, 1),
        "avg_views": avg_views,
        "engine_ranking": engine_ranking,
        "palette_ranking": palette_ranking,
        "boosted_engines": boosted_engines,
        "watch_engines": watch_engines,
        "boosted_palettes": boosted_palettes,
        "top_videos": top_videos,
        "underperforming": underperforming,
        "best_hour_utc": best_hour_utc,
        "queue_count": queue_count,
        "queued_files": [os.path.basename(p) for p in queued_mp4s],
        "alerts": alerts,
        "health_ok": len(alerts) == 0,
    }


# ==============================================================================
# 3. العقل الترويجي الذكي عبر Groq (اكتشاف تلقائي للنماذج المتاحة + fallback آمن)
# ==============================================================================
def _discover_groq_models(headers: dict) -> list:
    preferred = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "moonshotai/kimi-k2-instruct",
        "gemma2-9b-it",
    ]
    discovered = []
    try:
        r = requests.get(GROQ_MODELS_URL, headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json().get("data") or []
            available_ids = [
                str(m.get("id") or "")
                for m in data
                if m.get("id")
                and "whisper" not in str(m.get("id")).lower()
                and "guard" not in str(m.get("id")).lower()
            ]
            for p in preferred:
                if p in available_ids and p not in discovered:
                    discovered.append(p)
            for aid in available_ids:
                if aid not in discovered:
                    discovered.append(aid)
    except Exception:
        pass

    for p in preferred:
        if p not in discovered:
            discovered.append(p)
    return discovered[:5]


def _call_groq_json(groq_key: str, prompt: str) -> tuple:
    headers = {
        "Authorization": f"Bearer {groq_key}",
        "Content-Type": "application/json",
    }
    models = _discover_groq_models(headers)

    for model_name in models:
        for use_json_mode in (True, False):
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.72,
            }
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}

            try:
                r = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=25)
                if r.status_code != 200:
                    err_snippet = (r.text or "").replace("\n", " ")[:160]
                    print(
                        f"[Stage 3 Groq] HTTP {r.status_code} ({model_name}, json_mode={use_json_mode}): {err_snippet}",
                        flush=True,
                    )
                    if r.status_code in (401, 403, 429):
                        return None, ""
                    if r.status_code == 404:
                        break
                    continue

                raw = r.json()["choices"][0]["message"]["content"]
                s, e = raw.find("{"), raw.rfind("}")
                if s == -1 or e <= s:
                    print(f"[Stage 3 Groq] No JSON object found in response ({model_name}).", flush=True)
                    continue

                parsed = json.loads(raw[s:e + 1], strict=False)
                if isinstance(parsed, dict):
                    return parsed, model_name
            except Exception as ex:
                print(
                    f"[Stage 3 Groq] Exception ({model_name}, json_mode={use_json_mode}): {str(ex)[:140]}",
                    flush=True,
                )

    return None, ""


def generate_growth_coaching(yt_data: dict, analysis: dict, spec: dict) -> dict:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    latest_v = analysis["enriched_videos"][0] if analysis["enriched_videos"] else None
    top_v = analysis["top_videos"][0] if analysis["top_videos"] else None
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None
    comments = yt_data.get("recent_comments", [])

    fallback = {
        "ai_source": "local_fallback",
        "diagnosis_ar": (
            f"متوسط مشاهدات القناة حالياً {analysis['avg_views']} مشاهدة. "
            + (
                f"أقوى فيديو أداءً هو '{top_v['title']}' بـ {top_v['views']:,} مشاهدة."
                if top_v
                else "القناة في مرحلة التأسيس؛ الاستمرارية اليومية وتنويع المحركات هما المفتاح الآن."
            )
        ),
        "title_guidance_en": "Lead with crisp numbers or concrete geometry contrast in under 36 chars (e.g. '1,000 rays', '375 orbs').",
        "pinned_comment_en": (
            "At what exact second did the pattern lock into place for you? Drop the timestamp below!"
            if not latest_v
            else f"Which moment in '{latest_v['title'][:32]}' looked most satisfying to you? Drop the timestamp!"
        ),
        "community_poll": {
            "question_en": "Which CortexLab physics simulation should we code next?",
            "options_en": [
                "2,500 Optical Laser Caustics",
                "Triple Chaos Pendulum",
                "Fibonacci Spiral Galaxy",
                "500 Orbs Ellipse Reflection",
            ],
        },
        "rescue_title_en": "Watch pure math bend 3D waves #shorts" if under_v else "",
        "suggested_replies": [
            {
                "author": c["author"],
                "comment": c["text"],
                "reply_en": "Thanks for watching! We code every simulation from scratch in Python — what physics law should we test next?",
            }
            for c in comments[:3]
        ],
    }

    if not groq_key:
        print("[Stage 3 Groq] GROQ_API_KEY is empty; using local fallback.", flush=True)
        return fallback

    compact_context = {
        "channel": yt_data.get("channel", {}),
        "avg_views": analysis["avg_views"],
        "median_views": analysis["median_views"],
        "top_videos": [
            {"title": v["title"], "views": v["views"], "engine": v["engine_id"], "likes": v["likes"]}
            for v in analysis["top_videos"]
        ],
        "latest_video": (
            {"title": latest_v["title"], "views": latest_v["views"], "engine": latest_v["engine_id"]}
            if latest_v
            else None
        ),
        "underperforming_video": (
            {"title": under_v["title"], "views": under_v["views"], "age_hours": under_v["age_hours"], "engine": under_v["engine_id"]}
            if under_v
            else None
        ),
        "engine_ranking": analysis["engine_ranking"][:5],
        "recent_viewer_comments": comments[:3],
    }

    prompt = (
        "You are the YouTube Shorts Growth Strategist for 'CortexLab' (@CortexLabYT), "
        "a 100% original Python physics & math visual simulation channel.\n"
        f"Live Analytics Data:\n{json.dumps(compact_context, ensure_ascii=False)}\n\n"
        "Return ONLY a single valid JSON object (no markdown fences) with these exact keys:\n"
        "{\n"
        '  "diagnosis_ar": "2 to 3 crisp, practical Arabic sentences analyzing what succeeded, why any video stalled, and what Stage 1 should optimize next.",\n'
        '  "title_guidance_en": "1 short English instruction (max 140 chars) for Stage 1 to write higher-retention titles based on top winners.",\n'
        '  "pinned_comment_en": "1 short engaging English question (max 135 chars) to pin on the latest video to boost comments & loop watch-time.",\n'
        '  "community_poll": {\n'
        '    "question_en": "Short intriguing English poll question for YouTube Posts tab (max 95 chars)",\n'
        '    "options_en": ["Option 1 (max 45 chars)", "Option 2", "Option 3", "Option 4"]\n'
        '  },\n'
        '  "rescue_title_en": "If underperforming_video is not null, suggest 1 stronger curiosity-driven English Shorts title (max 50 chars), else empty string",\n'
        '  "suggested_replies": [{"author": "...", "comment": "...", "reply_en": "Short warm human English reply (max 130 chars)"}]\n'
        "}\n"
        "Strict rules: 100% YPP-safe, zero spam, natural scientific curiosity."
    )

    parsed, used_model = _call_groq_json(groq_key, prompt)
    if not parsed:
        print("[Stage 3 Brain] Falling back to local coaching bank.", flush=True)
        return fallback

    out = dict(fallback)
    out["ai_source"] = f"groq:{used_model}"
    if str(parsed.get("diagnosis_ar") or "").strip():
        out["diagnosis_ar"] = str(parsed["diagnosis_ar"]).strip()[:450]
    if str(parsed.get("title_guidance_en") or "").strip():
        out["title_guidance_en"] = re.sub(r"[^\x20-\x7E]", " ", str(parsed["title_guidance_en"])).strip()[:160]
    if str(parsed.get("pinned_comment_en") or "").strip():
        out["pinned_comment_en"] = str(parsed["pinned_comment_en"]).strip()[:160]
    poll = parsed.get("community_poll")
    if isinstance(poll, dict) and poll.get("question_en") and isinstance(poll.get("options_en"), list) and len(poll["options_en"]) >= 2:
        out["community_poll"] = {
            "question_en": str(poll["question_en"]).strip()[:110],
            "options_en": [str(x).strip()[:55] for x in poll["options_en"][:4]],
        }
    if under_v and str(parsed.get("rescue_title_en") or "").strip():
        out["rescue_title_en"] = str(parsed["rescue_title_en"]).strip()[:60]
    if isinstance(parsed.get("suggested_replies"), list) and parsed["suggested_replies"]:
        clean_rep = []
        for rep in parsed["suggested_replies"][:3]:
            if isinstance(rep, dict) and rep.get("reply_en"):
                clean_rep.append({
                    "author": str(rep.get("author", "Viewer"))[:35],
                    "comment": str(rep.get("comment", ""))[:120],
                    "reply_en": str(rep.get("reply_en", "")).strip()[:160],
                })
        if clean_rep:
            out["suggested_replies"] = clean_rep

    print(f"[Stage 3 Brain] Coaching generated via Groq ({used_model}).", flush=True)
    return out


# ==============================================================================
# 4. حفظ ذاكرة الاستراتيجية لـ Stage 1 + كتابة التقرير + الإرسال إلى تيليغرام
# ==============================================================================
def save_strategy_and_report(yt_data: dict, analysis: dict, coaching: dict):
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    strategy = {
        "updated_at_utc": now_iso,
        "ai_source": coaching.get("ai_source", "local_fallback"),
        "ypp_diversity_guard": True,
        "boosted_engines": analysis["boosted_engines"],
        "watch_engines": analysis["watch_engines"],
        "boosted_palettes": analysis["boosted_palettes"],
        "best_hour_utc": analysis["best_hour_utc"],
        "title_guidance": coaching["title_guidance_en"],
        "channel_snapshot": yt_data.get("channel", {}),
        "avg_views": analysis["avg_views"],
        "median_views": analysis["median_views"],
        "queue_count": analysis["queue_count"],
        "alerts": analysis["alerts"],
    }
    with open(STRATEGY_FILE, "w", encoding="utf-8") as f:
        json.dump(strategy, f, indent=2, ensure_ascii=False)

    ch = yt_data.get("channel", {})
    lines = [
        f"# CortexLab Growth Brain Report ({now_iso})",
        f"- AI Source: {coaching.get('ai_source', 'local_fallback')}",
        f"- Subscribers: {ch.get('subscribers', 0)} | Total Views: {ch.get('total_views', 0)} | Videos: {ch.get('video_count', 0)}",
        f"- Queue (`Ready_To_Publish`): {analysis['queue_count']} video(s)",
        f"- Boosted Engines (sent to Stage 1): {analysis['boosted_engines']}",
        f"- Watch Engines: {analysis['watch_engines']}",
        f"- Alerts: {analysis['alerts'] or 'None (All Healthy)'}",
        "",
        "## Diagnosis",
        coaching["diagnosis_ar"],
        "",
        "## Ready Pinned Comment",
        coaching["pinned_comment_en"],
        "",
        "## Community Poll",
        coaching["community_poll"]["question_en"],
    ] + [f"- {opt}" for opt in coaching["community_poll"]["options_en"]]

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[Stage 3 Brain] Saved {STRATEGY_FILE} and {REPORT_FILE}.", flush=True)


def _esc(text: str) -> str:
    return html.escape(str(text or ""), quote=False)


def build_telegram_messages(yt_data: dict, analysis: dict, coaching: dict) -> list:
    ch = yt_data.get("channel", {})
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today = now_utc.strftime("%Y-%m-%d")
    slot_lbl = "المسائي" if now_utc.hour >= 18 else "الصباحي"
    health_badge = "✅ النظام سليم ويعمل بكفاءة" if analysis["health_ok"] else "⚠️ تنبيه يحتاج انتباهك"

    parts = [
        f"🧠 <b>تقرير العقل الذكي ({slot_lbl}) — CortexLabYT</b> ({today})",
        f"📊 <b>الإحصاءات:</b> {ch.get('subscribers', 0)} مشترك | {ch.get('total_views', 0):,} مشاهدة | {ch.get('video_count', 0)} فيديو",
        f"📦 <b>الطابور (Ready_To_Publish):</b> {analysis['queue_count']} فيديو جاهز",
        f"🛡 <b>حالة النظام:</b> {health_badge}",
    ]

    if analysis["alerts"]:
        parts.append("\n🚨 <b>تنبيهات الأعطال:</b>")
        for al in analysis["alerts"]:
            parts.append(f"• {_esc(al)}")

    if analysis["top_videos"]:
        parts.append("\n🏆 <b>أقوى الفيديوهات أداءً:</b>")
        for v in analysis["top_videos"]:
            eng_lbl = f" [{v['engine_id']}]" if v["engine_id"] != "unknown" else ""
            parts.append(f"• <b>{v['views']:,} مشاهدة</b> (❤️ {v['likes']}) — {_esc(v['title'][:42])}{_esc(eng_lbl)}")

    if analysis["underperforming"]:
        uv = analysis["underperforming"][0]
        parts.append(
            f"\n📉 <b>فيديو متعثر ({uv['views']} مشاهدة بعد {int(uv['age_hours'])} ساعة):</b>\n"
            f"• {_esc(uv['title'])}"
        )
        if coaching.get("rescue_title_en"):
            parts.append(f"💡 <b>عنوان بديل مقترح (المس للنسخ):</b>\n<code>{_esc(coaching['rescue_title_en'])}</code>")

    parts.append(f"\n🎯 <b>تشخيص العقل وتوجيه Stage 1:</b>\n{_esc(coaching['diagnosis_ar'])}")
    if analysis["boosted_engines"]:
        parts.append(f"🚀 <b>المحركات المعزَّزة (مع حماية التنوع):</b> <code>{_esc(', '.join(analysis['boosted_engines']))}</code>")

    latest_v = analysis["enriched_videos"][0] if analysis["enriched_videos"] else None
    latest_lbl = f" ({_esc(latest_v['title'][:36])})" if latest_v else ""
    parts.append(
        f"\n📌 <b>تعليق مثبّت جاهز لأحدث فيديو{latest_lbl} (المس للنسخ):</b>\n"
        f"<code>{_esc(coaching['pinned_comment_en'])}</code>"
    )
    if latest_v:
        parts.append(f"🔗 {latest_v['url']}")

    is_manual = os.getenv("GITHUB_EVENT_NAME", "") == "workflow_dispatch"
    if (now_utc.weekday() in (2, 6) and now_utc.hour >= 18) or is_manual:
        poll = coaching["community_poll"]
        opts_txt = "\n".join([f"{i + 1}) {opt}" for i, opt in enumerate(poll["options_en"])])
        parts.append(
            f"\n📣 <b>استطلاع جاهز لتبويب Posts (المس للنسخ):</b>\n"
            f"<code>{_esc(poll['question_en'])}</code>\n"
            f"<code>{_esc(opts_txt)}</code>"
        )

    if coaching.get("suggested_replies"):
        parts.append("\n💬 <b>تعليقات جديدة وردود جاهزة (المس للنسخ):</b>")
        for rep in coaching["suggested_replies"][:3]:
            parts.append(
                f"👤 <b>{_esc(rep['author'])}:</b> <i>{_esc(rep['comment'])}</i>\n"
                f"↩️ <code>{_esc(rep['reply_en'])}</code>"
            )

    full_text = "\n".join(parts)
    chunks, cur = [], ""
    for line in full_text.split("\n"):
        if len(cur) + len(line) + 1 > 3800:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks


def send_telegram_report(messages: list):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Stage 3 Telegram] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing; skipping send.", flush=True)
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for idx, msg in enumerate(messages, 1):
        try:
            r = requests.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": msg,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            if r.status_code == 200:
                print(f"[Stage 3 Telegram] Message {idx}/{len(messages)} delivered successfully.", flush=True)
            else:
                print(f"[Stage 3 Telegram] Delivery warning ({r.status_code}): {r.text[:200]}", flush=True)
        except Exception as e:
            print(f"[Stage 3 Telegram] Send error: {str(e)[:120]}", flush=True)


def main():
    print("=== Stage 3: CortexLab Growth Brain & Watchdog Starting ===", flush=True)
    spec = _load_json(SPEC_FILE, {})
    history_path = _find_history_path()
    history = _load_json(history_path, [])
    if not isinstance(history, list):
        history = []

    handle = str(spec.get("channel_handle") or "@CortexLabYT")
    yt_key = os.getenv("YOUTUBE_API_KEY", "").strip()

    yt_data = fetch_youtube_channel_data(yt_key, handle)
    analysis = analyze_performance_and_health(yt_data, history, spec)
    coaching = generate_growth_coaching(yt_data, analysis, spec)

    save_strategy_and_report(yt_data, analysis, coaching)
    msgs = build_telegram_messages(yt_data, analysis, coaching)
    send_telegram_report(msgs)

    print("=== Stage 3 Completed Successfully ===", flush=True)


if __name__ == "__main__":
    main()
