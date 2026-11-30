import datetime
import html
import json
import os
import random
import re
import subprocess
import urllib.parse
import requests
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# قائمة سوداء صارمة للمحتوى غير المناسب للربح أو المخالف لسياسات الإعلانات
UNSAFE_TITLE_KEYWORDS = (
    "nsfw", "18+", "uncensored", "explicit", "roast battle brutal",
    "fight", "knockout", "prank gone wrong violent", "injury", "blood",
    "political debate", "election", "politics", "news report", "lecture",
    "sermon", "church", "compilation", "try not to laugh",
)


def load_history() -> list:
    if not os.path.exists(config.HISTORY_FILE):
        return []
    try:
        with open(config.HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def record_episode_history(episode: dict, filename: str):
    history = load_history()
    history.append({
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "filename": filename,
        "title": episode.get("title", ""),
        "source_video_id": episode.get("source_video_id", ""),
        "source_channel": episode.get("source_channel", ""),
        "clip_start": episode.get("clip_start", 0),
        "clip_end": episode.get("clip_end", 0),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-100:], f, indent=2, ensure_ascii=False)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object found in response.")
    return json.loads(txt[s:e + 1])


def _call_groq_json(messages: list, temperature: float = 0.5) -> dict:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing in GitHub Secrets.")

    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    last_err = ""
    for model_name in config.GROQ_TEXT_MODELS:
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=50)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_json_object(content)
            last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:160]}"
            print(f"[Brain] Groq fallback ({last_err})")
        except Exception as e:
            last_err = f"{model_name} error: {str(e)[:140]}"
            print(f"[Brain] Groq note ({last_err})")

    raise RuntimeError(f"All Groq text models failed. Last error: {last_err}")


def _search_cc_comedy_candidates(query: str, limit: int = 16) -> list:
    """يبحث في يوتيوب حصراً بفلتر Creative Commons (sp=EgIwAQ%3D%3D) لإيجاد فيديوهات كوميديا واقعية."""
    encoded = urllib.parse.quote_plus(query)
    search_url = f"https://www.youtube.com/results?search_query={encoded}&sp=EgIwAQ%3D%3D"
    candidates = []

    for profile in config.get_ytdlp_rescue_profiles()[:2]:
        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-json",
            "--no-warnings",
            "--socket-timeout", "15",
            "--playlist-end", str(limit),
            *profile,
            search_url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode == 0 and res.stdout:
                for line in res.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        vid_id = str(item.get("id") or "").strip()
                        title = str(item.get("title") or "").strip()
                        dur = float(item.get("duration") or 0.0)
                        if not vid_id or len(vid_id) != 11:
                            continue
                        low_t = title.lower()
                        if any(bad in low_t for bad in UNSAFE_TITLE_KEYWORDS):
                            continue
                        if dur > 0 and not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                            continue
                        candidates.append({
                            "id": vid_id,
                            "url": f"https://www.youtube.com/watch?v={vid_id}",
                            "title": title,
                            "duration": dur,
                        })
                    except Exception:
                        continue
                if candidates:
                    return candidates
        except Exception as e:
            print(f"[Research] Search profile skipped for '{query}': {str(e)[:120]}")

    return candidates


def _vtt_ts_to_sec(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def _parse_vtt_clean(vtt_path: str) -> list:
    """ينظّف ملف ترجمة VTT ويزيل التكرار التلقائي في ترجمة يوتيوب ويعيد قائمة (start, end, text)."""
    with open(vtt_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    blocks = re.split(r"\r?\n\r?\n+", raw)
    entries = []
    time_re = re.compile(r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})")

    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        t_idx = -1
        m = None
        for idx, ln in enumerate(lines):
            m = time_re.search(ln)
            if m:
                t_idx = idx
                break
        if t_idx == -1 or not m:
            continue

        start_s = _vtt_ts_to_sec(m.group(1))
        end_s = _vtt_ts_to_sec(m.group(2))
        text_raw = " ".join(lines[t_idx + 1:])
        text_raw = re.sub(r"<[^>]+>", " ", text_raw)
        text_raw = html.unescape(text_raw)
        text_clean = re.sub(r"\s+", " ", text_raw).strip()
        if not text_clean or text_clean.lower() in ("[music]", "[applause]"):
            continue

        if entries:
            prev_s, prev_e, prev_t = entries[-1]
            if text_clean.lower() == prev_t.lower():
                entries[-1] = (prev_s, max(prev_e, end_s), prev_t)
                continue
            if prev_t.lower() in text_clean.lower() and (start_s - prev_s) < 4.5:
                entries[-1] = (prev_s, max(prev_e, end_s), text_clean)
                continue
            if text_clean.lower() in prev_t.lower() and (start_s - prev_s) < 3.0:
                continue

        entries.append((start_s, end_s, text_clean))

    return entries


def _find_english_vtt_urls(info: dict) -> list:
    """يستخرج روابط ترجمة VTT الإنجليزية من بيانات yt-dlp (مع تفضيل الترجمة اليدوية ثم التلقائية)."""
    preferred_keys = ("en", "en-orig", "en-US", "en-GB", "en-CA", "en-AU")
    urls = []

    for field in ("subtitles", "automatic_captions"):
        tracks = info.get(field)
        if not isinstance(tracks, dict) or not tracks:
            continue

        ordered_keys = []
        for pk in preferred_keys:
            if pk in tracks:
                ordered_keys.append(pk)
        for k in tracks.keys():
            kl = str(k).lower()
            if (kl == "en" or kl.startswith("en-") or kl.startswith("en_")) and k not in ordered_keys:
                ordered_keys.append(k)

        for key in ordered_keys:
            fmts = tracks.get(key) or []
            if not isinstance(fmts, list):
                continue
            for fmt in fmts:
                if isinstance(fmt, dict) and str(fmt.get("ext", "")).lower() == "vtt" and fmt.get("url"):
                    urls.append((field, key, fmt["url"]))
                    break

    return urls


def _download_vtt_fast(vtt_urls: list, out_vtt: str) -> bool:
    """يسحب ملف VTT مباشرة عبر curl (عبر WARP ثم مباشرة) خلال أقل من ثانية."""
    proxy_opts = []
    if config.YT_PROXY:
        curl_proxy = config.YT_PROXY.replace("socks5://", "socks5h://")
        proxy_opts.append(["--proxy", curl_proxy])
    proxy_opts.append([])

    for _, _, url in vtt_urls[:3]:
        for p_args in proxy_opts:
            if os.path.exists(out_vtt):
                os.remove(out_vtt)
            cmd = [
                "curl", "-fsSL",
                "--max-time", "18",
                "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                *p_args,
                "-o", out_vtt,
                url,
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=22)
                if res.returncode == 0 and os.path.exists(out_vtt) and os.path.getsize(out_vtt) > 150:
                    with open(out_vtt, "r", encoding="utf-8", errors="ignore") as f:
                        sample = f.read(1200)
                    if "-->" in sample:
                        return True
            except Exception:
                pass
    return False


def _download_vtt_ytdlp_fallback(video_url: str, video_id: str, tmp_dir: str, profile: list) -> str:
    """مسار احتياطي عبر yt-dlp مع --no-simulate لحفظ ملف الترجمة فعلياً على القرص."""
    sub_prefix = os.path.join(tmp_dir, f"sub_{video_id}")
    for fn in os.listdir(tmp_dir):
        if fn.startswith(f"sub_{video_id}"):
            try:
                os.remove(os.path.join(tmp_dir, fn))
            except Exception:
                pass

    cmd = [
        "yt-dlp",
        "-q",
        "--no-warnings",
        "--no-playlist",
        "--no-simulate",
        "--skip-download",
        "--socket-timeout", "15",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs", "en,en-orig,en-US,en-GB",
        "--sub-format", "vtt",
        "-o", sub_prefix,
        *profile,
        video_url,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=35)
    except Exception:
        return ""

    vtt_files = [
        os.path.join(tmp_dir, fn)
        for fn in os.listdir(tmp_dir)
        if fn.startswith(f"sub_{video_id}") and fn.endswith(".vtt")
    ]
    if not vtt_files:
        return ""
    vtt_files.sort(key=lambda p: (0 if ".en.vtt" in p else 1, len(p)))
    return vtt_files[0]


def _fetch_verified_cc_metadata_and_transcript(video_url: str, video_id: str, tmp_dir: str) -> tuple:
    """
    1. يسحب بيانات الفيديو فقط عبر --dump-single-json ويتحقق بصرامة من رخصة Creative Commons.
    2. يستخرج الترجمة الإنجليزية مباشرة من روابط البيانات (أو عبر yt-dlp --no-simulate كاحتياطي).
    """
    os.makedirs(tmp_dir, exist_ok=True)
    last_err = ""

    for profile in config.get_ytdlp_rescue_profiles()[:3]:
        cmd = [
            "yt-dlp",
            "-q",
            "--no-warnings",
            "--no-playlist",
            "--skip-download",
            "--dump-single-json",
            "--socket-timeout", "15",
            *profile,
            video_url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
            if res.returncode != 0 or not res.stdout.strip():
                last_err = (res.stderr or "")[-200:].replace("\n", " ")
                continue

            info = _extract_json_object(res.stdout)
            license_str = str(info.get("license") or "").strip()
            if "creative commons" not in license_str.lower():
                return False, f"Not Creative Commons (license='{license_str or 'Standard'}')", None

            if info.get("is_live") or info.get("was_live"):
                return False, "Skipped live stream.", None

            age_limit = int(info.get("age_limit") or 0)
            if age_limit >= 18:
                return False, f"Age-restricted video (age_limit={age_limit}).", None

            dur = float(info.get("duration") or 0.0)
            if not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                return False, f"Duration {dur:.0f}s outside bounds.", None

            # جلب الترجمة الإنجليزية من الروابط داخل JSON أولاً (سريع جداً وموثوق)
            vtt_urls = _find_english_vtt_urls(info)
            vtt_path = os.path.join(tmp_dir, f"fast_{video_id}.vtt")
            got_vtt = False
            if vtt_urls:
                got_vtt = _download_vtt_fast(vtt_urls, vtt_path)

            # مسار احتياطي عبر yt-dlp --no-simulate إذا لم يُسحب الملف عبر curl
            if not got_vtt:
                fb_vtt = _download_vtt_ytdlp_fallback(video_url, video_id, tmp_dir, profile)
                if fb_vtt:
                    vtt_path = fb_vtt
                    got_vtt = True

            if not got_vtt:
                return False, "No downloadable English transcript available.", None

            entries = _parse_vtt_clean(vtt_path)
            if len(entries) < 16:
                return False, f"Transcript too sparse ({len(entries)} cues).", None

            channel = str(info.get("channel") or info.get("uploader") or "Creator").strip()
            payload = {
                "video_id": video_id,
                "url": video_url,
                "title": str(info.get("title") or "").strip(),
                "channel": channel,
                "license": license_str,
                "duration": dur,
                "entries": entries,
            }
            return True, "Verified CC + English transcript", payload
        except Exception as e:
            last_err = str(e)[:150]

    return False, f"Metadata/sub fetch failed: {last_err}", None


def _build_transcript_window(entries: list, max_chars: int = 12500) -> str:
    """يبني نافذة نصية واضحة بطوابع زمنية بالثواني [124s] لسهولة ودقة اختيار اللقطة بـ Groq."""
    lines = [f"[{int(round(s))}s] {txt}" for s, _, txt in entries]
    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return full_text

    start_idx = random.randint(min(5, len(lines) - 1), max(min(5, len(lines) - 1), len(lines) // 2))
    out = []
    size = 0
    for ln in lines[start_idx:]:
        if size + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out)


def _hunter_pick_funniest_clip(source_data: dict, transcript_chunk: str, recent_titles: list) -> dict:
    """العقل الأول: صياد اللقطات الكوميدية الذي يحدد أضحك 24-38 ثانية في الفيديو."""
    system_prompt = (
        "You are an elite viral YouTube Shorts Comedy Clip Editor (like Opus Clip's top human editor).\n"
        "Your job is to scan a timestamped transcript of a REAL Creative Commons comedy video "
        "(stand-up comedy, crowd work, funny podcast, or hilarious interview) and extract the SINGLE FUNNIEST, "
        "most self-contained, advertiser-friendly moment for YouTube Shorts.\n\n"
        "STRICT SELECTION RULES:\n"
        "1. DURATION: (clip_end - clip_start) MUST be strictly between 22 and 38 seconds.\n"
        "2. SELF-CONTAINED JOKE: Must start right at the beginning of a clear setup sentence and end right AFTER the punchline + crowd laugh/reaction (never cut mid-word or mid-joke!).\n"
        "3. MONETIZATION SAFETY: Zero slurs, zero hate speech, zero graphic/sexual explicitness, zero heavy F-bomb profanity spam. Pick clean or PG-13 hilarious everyday humor (relationships, work, family, crowd work, relatable life).\n"
        "4. TRANSFORMATIVE FRAMING: Write a short, witty top 'hook_banner' (4 to 8 words max) that frames the joke for scrollers without spoiling the punchline.\n"
        "5. If the transcript has NO genuinely funny moment or is just boring talking/politics/lecture, set 'is_funny': false.\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Source Video Title: {source_data['title']}\n"
        f"Source Creator: {source_data['channel']} ({source_data['license']})\n"
        f"Total Video Duration: {int(source_data['duration'])} seconds\n"
        f"Recent channel titles to avoid repeating: {recent_titles}\n\n"
        f"TIMESTAMPED TRANSCRIPT (timestamps in seconds):\n{transcript_chunk}\n\n"
        "Return JSON with EXACT schema:\n"
        "{\n"
        '  "is_funny": true or false,\n'
        '  "clip_start": integer_seconds,\n'
        '  "clip_end": integer_seconds,\n'
        '  "punchline_sec": integer_seconds_inside_clip,\n'
        '  "title": "Viral US YouTube Shorts title under 56 chars",\n'
        '  "hook_banner": "4 to 8 witty words shown at top of screen (e.g. Wait for his brutal comeback)",\n'
        '  "description": "Funny 1-sentence caption + #shorts #comedy #funny #standup",\n'
        '  "pinned_comment": "Relatable debate question to spark comments",\n'
        '  "topic_fingerprint": "3_word_unique_slug",\n'
        '  "why_funny": "1-sentence explanation of the setup and punchline"\n'
        "}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.45,
    )


def _auditor_verify_clip(proposal: dict, source_data: dict, clip_transcript: str) -> dict:
    """العقل الثاني: مدقق الكوميديا وأمان تحقيق الدخل قبل تحميل الفيديو."""
    system_prompt = (
        "You are a ruthless YouTube Shorts Monetization & Comedy Quality Auditor.\n"
        "Inspect the selected clip transcript and metadata, and either APPROVE+UPGRADE it or REJECT it.\n"
        "Check these 4 strict rules:\n"
        "1. REAL LAUGH FACTOR: Does this clip actually have a funny setup and payoff that makes strangers laugh or smile? Reject dry explanations, intros, promos, or rambling.\n"
        "2. YOUTUBE MONETIZATION SAFETY: Reject immediately if it contains slurs, hate speech, dangerous acts, child harm, or excessive harsh profanity that causes yellow-icon demonetization.\n"
        "3. STANDALONE CLARITY: Does the joke make complete sense on its own without watching the rest of the video?\n"
        "4. HOOK & TITLE POLISH: Upgrade 'hook_banner' (4 to 8 words max, never spoil the punchline) and 'title' (under 56 chars) for maximum US Shorts retention.\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "approved": true or false,\n'
        '  "brain_qa_score": integer 1 to 10,\n'
        '  "title": "upgraded title",\n'
        '  "hook_banner": "upgraded 4-8 word top banner",\n'
        '  "description": "upgraded description with #shorts",\n'
        '  "pinned_comment": "upgraded funny comment question",\n'
        '  "brain_qa_notes": "brief 1-sentence verdict"\n'
        "}"
    )

    user_prompt = (
        f"Source: {source_data['title']} by {source_data['channel']}\n"
        f"Proposed Clip ({proposal.get('clip_start')}s to {proposal.get('clip_end')}s):\n"
        f"CLIP TRANSCRIPT:\n{clip_transcript}\n\n"
        f"PROPOSED METADATA:\n{json.dumps(proposal, ensure_ascii=False)}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.25,
    )


def _extract_segment_text(entries: list, start_s: float, end_s: float) -> str:
    seg = [
        f"[{int(round(s))}s] {txt}"
        for s, e, txt in entries
        if e >= start_s - 1.0 and s <= end_s + 1.0
    ]
    return "\n".join(seg)


def discover_and_select_comedy_clip(work_dir: str) -> dict:
    """
    يبحث تلقائياً في فيديوهات الكوميديا الواقعية المرخّصة (Creative Commons)،
    يفحص الترجمة عبر العقل المزدوج، ويعيد أفضل لقطة معتمدة وجاهزة للتحميل والقص.
    """
    history = load_history()
    seen_vid_ids = {h.get("source_video_id") for h in history[-40:] if h.get("source_video_id")}
    recent_titles = [h.get("title", "") for h in history[-10:] if h.get("title")]

    queries = list(config.CC_COMEDY_QUERIES)
    random.shuffle(queries)
    sub_tmp = os.path.join(work_dir, "subs_tmp")

    checked_videos = 0
    max_checks = 10

    for q in queries[:6]:
        if checked_videos >= max_checks:
            break

        print(f"[Research] Searching Creative Commons real comedy: '{q}'")
        cands = _search_cc_comedy_candidates(q, limit=14)
        random.shuffle(cands)

        for cand in cands:
            if checked_videos >= max_checks:
                break
            if cand["id"] in seen_vid_ids:
                continue
            seen_vid_ids.add(cand["id"])

            checked_videos += 1
            print(f"[Research] Inspecting CC candidate #{checked_videos}/{max_checks}: {cand['title'][:60]} ({cand['id']})")
            ok, msg, src_data = _fetch_verified_cc_metadata_and_transcript(cand["url"], cand["id"], sub_tmp)
            if not ok or not src_data:
                print(f"[Research] Skipped {cand['id']}: {msg}")
                continue

            print(
                f"[Research] VERIFIED CC VIDEO: '{src_data['title'][:55]}' | "
                f"Creator: {src_data['channel']} | {len(src_data['entries'])} cues"
            )
            chunk = _build_transcript_window(src_data["entries"])

            try:
                proposal = _hunter_pick_funniest_clip(src_data, chunk, recent_titles)
                if not proposal.get("is_funny", False):
                    print(f"[Brain Hunter] Skipped {cand['id']}: No strong standalone funny moment found.")
                    continue

                c_start = max(0.0, float(proposal.get("clip_start", 0)))
                c_end = min(src_data["duration"], float(proposal.get("clip_end", 0)))
                c_dur = c_end - c_start
                if not (config.MIN_DURATION <= c_dur <= config.MAX_DURATION):
                    print(f"[Brain Hunter] Skipped {cand['id']}: Invalid clip duration ({c_dur:.1f}s).")
                    continue

                c_start = max(0.0, round(c_start - 0.8, 2))
                c_end = min(src_data["duration"], round(c_end + 1.4, 2))
                if c_end - c_start > config.MAX_DURATION - 1.5:
                    c_end = round(c_start + config.MAX_DURATION - 2.0, 2)

                clip_txt = _extract_segment_text(src_data["entries"], c_start, c_end)
                if len(clip_txt.split()) < 22:
                    print(f"[Brain Hunter] Skipped {cand['id']}: Clip transcript too sparse.")
                    continue

                audit = _auditor_verify_clip(proposal, src_data, clip_txt)
                score = int(audit.get("brain_qa_score") or 0)
                if not audit.get("approved", False) or score < config.MIN_BRAIN_QA_SCORE:
                    print(
                        f"[Monetization Auditor] Rejected {cand['id']} "
                        f"(score={score}/10): {audit.get('brain_qa_notes', 'not funny enough')}"
                    )
                    continue

                punch_abs = float(proposal.get("punchline_sec") or (c_start + (c_end - c_start) * 0.72))
                punch_rel = max(3.0, min((c_end - c_start) - 2.0, punch_abs - c_start))

                hook_banner = " ".join(
                    str(audit.get("hook_banner") or proposal.get("hook_banner") or "Wait for the punchline").strip().split()[:9]
                )
                title = str(audit.get("title") or proposal.get("title") or src_data["title"]).strip()[:70]
                desc = str(audit.get("description") or proposal.get("description") or f"{title} #shorts #comedy #funny").strip()
                if "#shorts" not in desc.lower():
                    desc = f"{desc} #shorts"
                credit_line = f"\n\nSource: {src_data['channel']} ({src_data['license']}) - {src_data['url']}"
                if src_data["url"] not in desc:
                    desc = desc + credit_line

                pinned = str(audit.get("pinned_comment") or proposal.get("pinned_comment") or "Rate this joke from 1 to 10!").strip()
                fp = str(proposal.get("topic_fingerprint") or f"cc_{cand['id']}").strip()

                episode = {
                    "source_video_id": src_data["video_id"],
                    "source_url": src_data["url"],
                    "source_title": src_data["title"],
                    "source_channel": src_data["channel"],
                    "source_license": src_data["license"],
                    "clip_start": c_start,
                    "clip_end": c_end,
                    "clip_duration": round(c_end - c_start, 2),
                    "punchline_rel_sec": round(punch_rel, 2),
                    "title": title,
                    "hook_banner": hook_banner,
                    "description": desc,
                    "pinned_comment": pinned,
                    "topic_fingerprint": fp,
                    "why_funny": str(proposal.get("why_funny", "")),
                    "brain_qa_score": score,
                    "brain_qa_notes": str(audit.get("brain_qa_notes", "Approved.")),
                }
                print(
                    f"[Monetization Auditor] APPROVED | Score={score}/10 | "
                    f"Clip={c_start:.1f}s-{c_end:.1f}s ({episode['clip_duration']:.1f}s) | "
                    f"Hook='{hook_banner}' | Notes: {episode['brain_qa_notes']}"
                )
                return episode
            except Exception as e:
                print(f"[Brain] Evaluation error on {cand['id']}: {str(e)[:150]}")

    raise RuntimeError(
        "Could not find a verified Creative Commons funny clip with English transcript after scanning candidates."
    )
