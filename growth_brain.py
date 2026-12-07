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

_BANNED_MODEL_SUBSTRINGS = (
    "whisper",
    "guard",
    "safeguard",
    "orpheus",
    "playai",
    "tts",
    "stt",
    "audio",
    "speech",
    "vision",
    "embed",
    "rerank",
    "moderation",
    "compound",
    "allam",
    "distil",
    "gpt-oss-20b",
)

_PREFERRED_MODELS = (
    "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct-0905",
    "moonshotai/kimi-k2-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)

_PROMPT_LEAK_MARKERS = (
    "underperforming_video",
    "pinned_comment",
    "pinned comment",
    "title_guidance",
    "diagnosis_ar",
    "community_poll",
    "rescue_title",
    "suggested_replies",
    "max 130",
    "max 140",
    "max 95",
    "max 50",
    "max 45",
    "option 1",
    "return only",
    "valid json",
    "what stage 1 should",
    "higher-retention titles based on",
    "short warm human",
    "ماكس",
    "كعلامات",
    "غير فارغ",
    "تقترح عنوان",
    "تحليل قصير باللغة العربية",
    "أسئلة جذابة باللغة",
    "لوضعها كعلامات",
    "رد دافئ وإنساني",
)

_BORING_TITLE_PHRASES = (
    "coded from scratch",
    "reflection law",
    "in python",
    "tutorial",
    "equation",
    "formula",
    "algorithm",
)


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


def _has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text or "")))


def _has_prompt_leak(text: str) -> bool:
    low = str(text or "").lower()
    return any(m in low for m in _PROMPT_LEAK_MARKERS)


def _is_clean_english(text: str, min_words: int = 3, max_len: int = 165) -> bool:
    s = str(text or "").strip()
    if not s or len(s) > max_len or _has_arabic(s) or _has_prompt_leak(s):
        return False
    ascii_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", s)
    return len(ascii_words) >= min_words


def _strip_thinking_tags(raw: str) -> str:
    txt = str(raw or "")
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I)
    return txt.strip()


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

    videos.sort(key=lambda x: x["age_hours"])

    recent_comments = []
    for v in videos[:5]:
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
# 2. التحليل العلمي وربط الفيديوهات بذاكرة المحركات + فحص الأعطال والتكدّس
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
        if e["avg_views"] >= max(250.0, median_views * 0.9)
    ][:3]

    watch_engines = [
        e["engine_id"]
        for e in engine_ranking
        if e["avg_views"] < max(120.0, median_views * 0.35)
    ][:4]

    boosted_palettes = [
        p["palette_id"]
        for p in palette_ranking
        if p["avg_views"] >= max(250.0, median_views * 0.9)
    ][:3]

    top_videos = sorted(enriched, key=lambda x: x["views"], reverse=True)[:3]
    underperforming = [
        v for v in enriched
        if v["age_hours"] >= 30.0 and v["views"] < max(120, int(median_views * 0.35))
    ][:3]

    # فحص تكدّس النشر (Cooldown) وحالة الطابور
    queued_mp4s = sorted(glob.glob(os.path.join(QUEUE_DIR, "*.mp4"))) if os.path.isdir(QUEUE_DIR) else []
    queue_count = len(queued_mp4s)
    alerts = []

    hours_since_last_publish = round(enriched[0]["age_hours"], 1) if enriched else None
    published_last_24h = sum(1 for v in enriched if v["age_hours"] <= 24.0)
    recent_stalled_streak = sum(1 for v in enriched[:3] if v["views"] < 100 and v["age_hours"] >= 12.0)
    cooldown_recommended = (published_last_24h >= 2) or (recent_stalled_streak >= 3)

    if yt_data.get("error"):
        alerts.append(f"تعذر قراءة بيانات يوتيوب: {yt_data['error']}")
    if published_last_24h >= 2:
        alerts.append(
            f"رصد تكدّس نشر ({published_last_24h} فيديوهات خلال 24 ساعة) — التزم بفيديو واحد يومياً دون تشغيل يدوي لتفادي تهدئة Shorts."
        )
    elif recent_stalled_streak >= 3:
        alerts.append(
            "آخر 3 فيديوهات توقفت دون 100 مشاهدة — القناة في تهدئة خوارزمية مؤقتة؛ حافظ على فيديو واحد يومياً فقط دون حذف أي فيديو."
        )

    if queue_count == 0:
        alerts.append("مجلد Ready_To_Publish فارغ حالياً — راجع سجل Stage 1 للتأكد من عدم تعثر الإنتاج.")
    elif queue_count >= 4:
        alerts.append(f"مجلد Ready_To_Publish ممتلئ ({queue_count} فيديوهات) — راجع سجل Stage 2 للتأكد من سحب Buffer.")

    if enriched and hours_since_last_publish is not None and hours_since_last_publish > 54.0:
        alerts.append(f"مرّ {int(hours_since_last_publish)} ساعة منذ آخر فيديو منشور على يوتيوب — تحقق من جدولة Stage 2 وBuffer.")
    elif not enriched and not yt_data.get("error"):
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
        "hours_since_last_publish": hours_since_last_publish,
        "published_last_24h": published_last_24h,
        "cooldown_recommended": cooldown_recommended,
        "queue_count": queue_count,
        "queued_files": [os.path.basename(p) for p in queued_mp4s],
        "alerts": alerts,
        "health_ok": len(alerts) == 0,
    }


# ==============================================================================
# 3. العقل الترويجي الذكي عبر Groq + بوابة فحص جودة صارمة (Anti-Hallucination)
# ==============================================================================
def _discover_groq_models(headers: dict) -> list:
    discovered = []
    try:
        r = requests.get(GROQ_MODELS_URL, headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json().get("data") or []
            available = []
            for m in data:
                mid = str(m.get("id") or "").strip()
                low = mid.lower()
                if not mid:
                    continue
                if any(bad in low for bad in _BANNED_MODEL_SUBSTRINGS):
                    continue
                available.append(mid)

            for pref in _PREFERRED_MODELS:
                if pref in available and pref not in discovered:
                    discovered.append(pref)
            for mid in available:
                if mid not in discovered:
                    discovered.append(mid)
    except Exception as ex:
        print(f"[Stage 3 Groq] Model discovery warning: {str(ex)[:110]}", flush=True)

    if not discovered:
        discovered = list(_PREFERRED_MODELS[:4])
    print(f"[Stage 3 Groq] Candidate chat models: {discovered[:5]}", flush=True)
    return discovered[:5]


def _validate_coaching_payload(parsed: dict, has_underperforming: bool) -> tuple:
    if not isinstance(parsed, dict):
        return False, "response is not a JSON object"

    diag = str(parsed.get("diagnosis_ar") or "").strip()
    if len(diag) < 35 or not _has_arabic(diag) or _has_prompt_leak(diag):
        return False, "diagnosis_ar failed Arabic/anti-leak check"

    guidance = str(parsed.get("title_guidance_en") or "").strip()
    if not _is_clean_english(guidance, min_words=4, max_len=165):
        return False, "title_guidance_en failed clean-English check"

    pinned = str(parsed.get("pinned_comment_en") or "").strip()
    if not _is_clean_english(pinned, min_words=5, max_len=165):
        return False, "pinned_comment_en failed clean-English check"

    poll = parsed.get("community_poll")
    if not isinstance(poll, dict):
        return False, "community_poll missing"
    q_en = str(poll.get("question_en") or "").strip()
    opts = poll.get("options_en")
    if not _is_clean_english(q_en, min_words=4, max_len=115) or not isinstance(opts, list) or len(opts) < 2:
        return False, "community_poll failed clean-English check"
    for opt in opts[:4]:
        if not _is_clean_english(str(opt), min_words=2, max_len=55):
            return False, "community_poll option failed clean-English check"

    if has_underperforming:
        rescue = str(parsed.get("rescue_title_en") or "").strip()
        low_r = rescue.lower()
        if (
            not _is_clean_english(rescue, min_words=3, max_len=58)
            or any(b in low_r for b in _BORING_TITLE_PHRASES)
        ):
            return False, "rescue_title_en failed quality check"

    return True, "ok"


def _call_groq_validated(groq_key: str, system_msg: str, user_msg: str, has_underperforming: bool) -> tuple:
    headers = {
        "Authorization": f"Bearer {groq_key}",
        "Content-Type": "application/json",
    }
    models = _discover_groq_models(headers)

    for model_name in models:
        for use_json_mode in (True, False):
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.65,
                "max_tokens": 900,
            }
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}

            try:
                r = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=28)
                if r.status_code != 200:
                    err_snippet = (r.text or "").replace("\n", " ")[:150]
                    print(
                        f"[Stage 3 Groq] HTTP {r.status_code} ({model_name}, json_mode={use_json_mode}): {err_snippet}",
                        flush=True,
                    )
                    if r.status_code in (401, 403, 429):
                        return None, ""
                    if r.status_code in (400, 404) and not use_json_mode:
                        break
                    continue

                raw = _strip_thinking_tags(r.json()["choices"][0]["message"]["content"])
                s, e = raw.find("{"), raw.rfind("}")
                if s == -1 or e <= s:
                    print(f"[Stage 3 Groq] No JSON found in output ({model_name}).", flush=True)
                    continue

                parsed = json.loads(raw[s:e + 1], strict=False)
                ok, reason = _validate_coaching_payload(parsed, has_underperforming)
                if ok:
                    return parsed, model_name
                print(
                    f"[Stage 3 Quality Gate] Rejected {model_name} (json_mode={use_json_mode}): {reason}",
                    flush=True,
                )
            except Exception as ex:
                print(
                    f"[Stage 3 Groq] Exception ({model_name}, json_mode={use_json_mode}): {str(ex)[:140]}",
                    flush=True,
                )

    return None, ""


def _build_local_fallback(analysis: dict, comments: list) -> dict:
    day_idx = datetime.datetime.now(datetime.timezone.utc).toordinal()
    latest_v = analysis["enriched_videos"][0] if analysis["enriched_videos"] else None
    top_v = analysis["top_videos"][0] if analysis["top_videos"] else None
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None

    if analysis["cooldown_recommended"]:
        diag = (
            f"أقوى فيديوهاتك حققت {top_v['views']:,} مشاهدة ({top_v['engine_id']}) بفضل العناوين البصرية الواضحة، "
            "بينما هبطت آخر الفيديوهات بسبب تكدّس النشر وضعف بعض العناوين التقنية. "
            "تم توجيه Stage 1 لاعتماد عناوين أرقام وفضول بصري فقط مع الالتزام بفيديو واحد يومياً لتجاوز التهدئة."
            if top_v
            else "تم رصد تكدّس نشر مؤقت؛ التزم بفيديو واحد يومياً وسيواصل Stage 1 التركيز على العناوين البصرية السريعة."
        )
    else:
        diag = (
            f"متوسط مشاهدات القناة حالياً {analysis['avg_views']} مشاهدة، ويتصدر فيديو '{top_v['title']}' بـ {top_v['views']:,} مشاهدة. "
            "يواصل Stage 1 تعزيز أنماط المحركات الأنجح مع حماية التنوع ومنع العناوين المدرسية لرفع نسبة البقاء."
            if top_v
            else "القناة في مرحلة التأسيس؛ الاستمرارية اليومية بفيديو واحد وعناوين الأرقام الواضحة هي المفتاح الآن."
        )

    pinned_bank = [
        "At what exact second did the pattern lock into place for you? Drop the timestamp!",
        "Did you expect the motion to converge like that? Tell us which second hit best!",
        "Which visual moment looked cleanest to you — the start or the final reveal?",
    ]
    rescue_bank = [
        "1,000 light beams trapped in one circle",
        "Watch 48 glowing orbs twist into 3D order",
        "375 orbs hit the exact same spot",
    ]
    poll_bank = [
        {
            "question_en": "Which visual physics challenge should we run next?",
            "options_en": [
                "2,500 Glowing Laser Reflections",
                "120 Chaos Double Pendulums",
                "500 Orbs One Focal Point",
                "Hex Crystal 500 Spheres",
            ],
        },
        {
            "question_en": "Which Shorts style do you enjoy watching most?",
            "options_en": [
                "Seamless Hypnotic Loops",
                "Chaos Exploding From Order",
                "Glowing Light Reflections",
                "Growing Orb Arena Speedup",
            ],
        },
    ]

    return {
        "ai_source": "local_fallback",
        "diagnosis_ar": diag,
        "title_guidance_en": "Lead with exact numbers and visual curiosity under 36 chars; never use tech or school words.",
        "pinned_comment_en": pinned_bank[day_idx % len(pinned_bank)],
        "community_poll": poll_bank[day_idx % len(poll_bank)],
        "rescue_title_en": rescue_bank[day_idx % len(rescue_bank)] if under_v else "",
        "suggested_replies": [
            {
                "author": c["author"],
                "comment": c["text"],
                "reply_en": "Glad you caught that! Which visual physics challenge should we run next on CortexLab?",
            }
            for c in comments[:3]
        ],
    }


def generate_growth_coaching(yt_data: dict, analysis: dict, spec: dict) -> dict:
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    latest_v = analysis["enriched_videos"][0] if analysis["enriched_videos"] else None
    under_v = analysis["underperforming"][0] if analysis["underperforming"] else None
    comments = yt_data.get("recent_comments", [])

    fallback = _build_local_fallback(analysis, comments)
    if not groq_key:
        print("[Stage 3 Groq] GROQ_API_KEY is empty; using local fallback.", flush=True)
        return fallback

    compact_context = {
        "channel": yt_data.get("channel", {}),
        "avg_views": analysis["avg_views"],
        "median_views": analysis["median_views"],
        "published_last_24h": analysis["published_last_24h"],
        "cooldown_recommended": analysis["cooldown_recommended"],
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
        "engine_ranking": analysis["engine_ranking"][:6],
        "recent_viewer_comments": comments[:3],
    }

    system_msg = (
        "You are a senior YouTube Shorts Growth Strategist for CortexLab (@CortexLabYT), "
        "a visual physics and geometry simulation channel.\n"
        "You MUST respond with ONE valid JSON object only, with NO markdown fences and NO extra text.\n"
        "CRITICAL RULE: Write REAL finished analysis and copy based on the numbers given. "
        "NEVER echo, paraphrase, or translate these instructions into the JSON values.\n"
        "Required JSON keys:\n"
        "- diagnosis_ar: 2 to 3 concrete sentences in natural Arabic referencing the actual channel view numbers, "
        "winning engines, why stalled videos dropped, and what Stage 1 should prioritize.\n"
        "- title_guidance_en: 1 concise English rule (under 140 chars) for Stage 1 to write punchy visual-curiosity titles with numbers and zero school/coding jargon.\n"
        "- pinned_comment_en: 1 natural English question (under 135 chars) tailored to latest_video to spark comments and replays.\n"
        "- community_poll: object with question_en (English, under 95 chars) and options_en (array of 4 short English choices, each under 45 chars).\n"
        "- rescue_title_en: if underperforming_video is present, 1 punchy visual English Shorts title (under 46 chars, no coding/school words); otherwise empty string.\n"
        "- suggested_replies: array of objects {author, comment, reply_en} with short warm natural English replies (under 130 chars) for each item in recent_viewer_comments."
    )

    user_msg = (
        "Analyze this live CortexLabYT performance snapshot and produce the JSON strategy object:\n"
        + json.dumps(compact_context, ensure_ascii=False)
    )

    parsed, used_model = _call_groq_validated(
        groq_key,
        system_msg,
        user_msg,
        has_underperforming=bool(under_v),
    )
    if not parsed:
        print("[Stage 3 Brain] All Groq models failed Quality Gate; using verified local coaching bank.", flush=True)
        return fallback

    out = dict(fallback)
    out["ai_source"] = f"groq:{used_model}"
    out["diagnosis_ar"] = str(parsed["diagnosis_ar"]).strip()[:450]
    out["title_guidance_en"] = re.sub(r"[^\x20-\x7E]", " ", str(parsed["title_guidance_en"])).strip()[:160]
    out["pinned_comment_en"] = re.sub(r"[^\x20-\x7E]", " ", str(parsed["pinned_comment_en"])).strip()[:160]

    poll = parsed["community_poll"]
    out["community_poll"] = {
        "question_en": re.sub(r"[^\x20-\x7E]", " ", str(poll["question_en"])).strip()[:110],
        "options_en": [
            re.sub(r"[^\x20-\x7E]", " ", str(x)).strip()[:52]
            for x in poll["options_en"][:4]
        ],
    }

    if under_v:
        out["rescue_title_en"] = re.sub(r"[^\x20-\x7E]", " ", str(parsed.get("rescue_title_en") or "")).strip()[:56]
    else:
        out["rescue_title_en"] = ""

    raw_reps = parsed.get("suggested_replies")
    if isinstance(raw_reps, list) and raw_reps:
        clean_rep = []
        for rep in raw_reps[:3]:
            if isinstance(rep, dict):
                r_en = str(rep.get("reply_en") or "").strip()
                if _is_clean_english(r_en, min_words=4, max_len=160):
                    clean_rep.append({
                        "author": str(rep.get("author", "Viewer"))[:35],
                        "comment": str(rep.get("comment", ""))[:120],
                        "reply_en": re.sub(r"[^\x20-\x7E]", " ", r_en).strip()[:155],
                    })
        if clean_rep:
            out["suggested_replies"] = clean_rep

    print(f"[Stage 3 Brain] Verified coaching generated via Groq ({used_model}).", flush=True)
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
        "hours_since_last_publish": analysis["hours_since_last_publish"],
        "published_last_24h": analysis["published_last_24h"],
        "cooldown_recommended": analysis["cooldown_recommended"],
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
        f"- Published in Last 24h: {analysis['published_last_24h']} | Cooldown Recommended: {analysis['cooldown_recommended']}",
        f"- Boosted Engines (sent to Stage 1): {analysis['boosted_engines']}",
        f"- Watch Engines: {analysis['watch_engines']}",
        f"- Alerts: {analysis['alerts'] or 'None (All Healthy)'}",
        "",
        "## Diagnosis",
        coaching["diagnosis_ar"],
        "",
        "## Title Guidance for Stage 1",
        coaching["title_guidance_en"],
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
        parts.append("\n🚨 <b>تنبيهات الأعطال والتكدّس:</b>")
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
    if analysis["watch_engines"]:
        parts.append(f"🔎 <b>محركات تحت المراقبة والتحسين:</b> <code>{_esc(', '.join(analysis['watch_engines']))}</code>")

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
