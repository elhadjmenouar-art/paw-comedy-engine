import datetime
import json
import os
import random
import re
import subprocess
import urllib.parse
import requests
import config
import media_engine as media

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_META_URL = "https://archive.org/metadata"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
DAILYMOTION_API_URL = "https://api.dailymotion.com/videos"

_SESSION_SEEN_IDS = set()

UNSAFE_OR_NON_EN_KEYWORDS = (
    "nsfw", "18+", "uncensored", "explicit", "roast battle brutal",
    "fight", "knockout", "injury", "blood", "political debate", "election",
    "politics", "news report", "lecture", "sermon", "church", "compilation",
    "hindi", "urdu", "tamil", "telugu", "punjabi", "kapil", "bollywood",
    "spanish", "español", "arabic", "french", "russian", "portuguese",
    "trailer", "promo", "commercial", "cartoon", "animation",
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
        "source_platform": episode.get("source_platform", ""),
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


def _transcribe_remote_audio_window(media_url: str, scan_offset: float, scan_dur: float, wav_path: str) -> list:
    """
    يسحب الصوت الخفيف فقط مباشرة عبر HTTP Range بدون تحميل الفيديو الكامل،
    ويفرّغه محلياً عبر Faster-Whisper مع إعادة الطوابع الزمنية الحقيقية للفيديو.
    """
    if os.path.exists(wav_path):
        os.remove(wav_path)

    cmd = [
        "ffmpeg", "-y",
        "-user_agent", config.HTTP_USER_AGENT,
        "-ss", f"{scan_offset:.2f}",
        "-i", media_url,
        "-t", f"{scan_dur:.2f}",
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        wav_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=65)
    if res.returncode != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 32_000:
        err_tail = (res.stderr or "")[-180:].replace("\n", " ")
        raise RuntimeError(f"FFmpeg audio stream failed: {err_tail}")

    model = media._get_whisper_model()
    segments, w_info = model.transcribe(wav_path, beam_size=1, vad_filter=True)
    det_lang = str(getattr(w_info, "language", "en") or "en").lower()
    det_prob = float(getattr(w_info, "language_probability", 1.0) or 1.0)

    if det_lang != "en" or det_prob < 0.72:
        raise RuntimeError(f"Non-English audio detected ({det_lang}, prob={det_prob:.2f})")

    entries = []
    total_words = 0
    for seg in segments:
        txt = re.sub(r"\s+", " ", (seg.text or "")).strip()
        if not txt:
            continue
        entries.append((round(float(seg.start) + scan_offset, 2), round(float(seg.end) + scan_offset, 2), txt))
        total_words += len(txt.split())

    if len(entries) < 12 or total_words < 55:
        raise RuntimeError(f"Spoken dialogue too sparse ({len(entries)} segments, {total_words} words)")

    return entries


# ==============================================================================
# المصدر 1: أرشيف الإنترنت (Internet Archive API — رخص CC / Public Domain مفتوحة 100%)
# ==============================================================================
def _discover_from_internet_archive(seen_ids: set, work_dir: str, max_checks: int = 4) -> list:
    results = []
    queries = list(config.ARCHIVE_COMEDY_QUERIES)
    random.shuffle(queries)
    headers = {"User-Agent": config.HTTP_USER_AGENT}
    checked = 0

    for q in queries[:3]:
        if checked >= max_checks or len(results) >= 2:
            break

        full_q = f"mediatype:(movies) AND ({q}) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)"
        params = {
            "q": full_q,
            "fl[]": ["identifier", "title", "creator", "licenseurl"],
            "sort[]": "downloads desc",
            "rows": 18,
            "page": random.randint(1, 3),
            "output": "json",
        }
        try:
            print(f"[Archive.org] Searching open-license comedy: {q}")
            resp = requests.get(ARCHIVE_SEARCH_URL, params=params, headers=headers, timeout=20)
            if resp.status_code != 200:
                continue
            docs = ((resp.json().get("response") or {}).get("docs")) or []
            random.shuffle(docs)

            for doc in docs:
                if checked >= max_checks or len(results) >= 2:
                    break
                ident = str(doc.get("identifier") or "").strip()
                title = str(doc.get("title") or ident).strip()
                if not ident or f"archive:{ident}" in seen_ids:
                    continue
                seen_ids.add(f"archive:{ident}")

                low_t = title.lower()
                if any(bad in low_t for bad in UNSAFE_OR_NON_EN_KEYWORDS):
                    continue

                checked += 1
                print(f"[Archive.org] Inspecting #{checked}/{max_checks}: '{title[:55]}' ({ident})")

                meta_resp = requests.get(f"{ARCHIVE_META_URL}/{ident}", headers=headers, timeout=20)
                if meta_resp.status_code != 200:
                    continue
                meta = meta_resp.json()
                md = meta.get("metadata") or {}
                lic_url = str(md.get("licenseurl") or doc.get("licenseurl") or "").strip()
                if not lic_url or ("creativecommons" not in lic_url.lower() and "publicdomain" not in lic_url.lower()):
                    continue

                # البحث عن أفضل ملف MP4 متوافق ومباشر داخل العنصر
                mp4_files = []
                for f in meta.get("files") or []:
                    fname = str(f.get("name") or "")
                    if not fname.lower().endswith(".mp4"):
                        continue
                    try:
                        sz = int(f.get("size") or 0)
                        length = float(f.get("length") or 0.0)
                    except Exception:
                        continue
                    if sz < 1_200_000 or sz > 240_000_000:
                        continue
                    if length > 0 and not (55.0 <= length <= 2700.0):
                        continue
                    mp4_files.append((sz, length, fname))

                if not mp4_files:
                    print(f"[Archive.org] Skipped {ident}: No suitable MP4 file found.")
                    continue

                # اختيار ملف متوسط الحجم لسرعة البث وجودة HD
                mp4_files.sort(key=lambda x: x[0])
                pick_sz, pick_len, pick_name = mp4_files[len(mp4_files) // 2]
                media_url = f"https://archive.org/download/{ident}/{urllib.parse.quote(pick_name)}"

                if pick_len <= 0:
                    pick_len = 360.0

                scan_offset = 10.0 if pick_len <= 420 else float(random.randint(20, int(min(300, pick_len - 370))))
                scan_dur = min(360.0, max(45.0, pick_len - scan_offset - 2.0))
                wav_tmp = os.path.join(work_dir, f"scan_arch_{ident[:18]}.wav")

                try:
                    entries = _transcribe_remote_audio_window(media_url, scan_offset, scan_dur, wav_tmp)
                except Exception as e:
                    print(f"[Archive.org] Skipped {ident}: {str(e)[:120]}")
                    continue
                finally:
                    if os.path.exists(wav_tmp):
                        os.remove(wav_tmp)

                creator_raw = md.get("creator") or doc.get("creator") or "Archive Creator"
                if isinstance(creator_raw, list):
                    creator_raw = creator_raw[0]
                creator = str(creator_raw).strip()[:40] or "Archive Creator"
                lic_label = "Public Domain" if "publicdomain" in lic_url.lower() else "Creative Commons"

                results.append({
                    "source_platform": "archive",
                    "video_id": f"archive:{ident}",
                    "url": f"https://archive.org/details/{ident}",
                    "media_url": media_url,
                    "title": title,
                    "channel": creator,
                    "license": lic_label,
                    "duration": float(entries[-1][1] + 5.0) if pick_len == 360.0 else pick_len,
                    "entries": entries,
                })
        except Exception as e:
            print(f"[Archive.org] Query error: {str(e)[:120]}")

    return results


# ==============================================================================
# المصدر 2: ويكيميديا كومنز (Wikimedia Commons API — رخص CC حرة 100%)
# ==============================================================================
def _discover_from_wikimedia(seen_ids: set, work_dir: str, max_checks: int = 3) -> list:
    results = []
    queries = list(config.WIKIMEDIA_COMEDY_QUERIES)
    random.shuffle(queries)
    headers = {"User-Agent": config.HTTP_USER_AGENT}
    checked = 0

    for q in queries[:2]:
        if checked >= max_checks or results:
            break

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:video {q}",
            "gsrnamespace": 6,
            "gsrlimit": 12,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "format": "json",
        }
        try:
            print(f"[Wikimedia] Searching open-license comedy videos: {q}")
            resp = requests.get(WIKIMEDIA_API_URL, params=params, headers=headers, timeout=20)
            if resp.status_code != 200:
                continue
            pages = ((resp.json().get("query") or {}).get("pages")) or {}
            page_list = list(pages.values())
            random.shuffle(page_list)

            for pg in page_list:
                if checked >= max_checks or results:
                    break
                title = str(pg.get("title") or "").replace("File:", "").strip()
                pageid = str(pg.get("pageid") or title)
                if f"wiki:{pageid}" in seen_ids:
                    continue
                seen_ids.add(f"wiki:{pageid}")

                if any(bad in title.lower() for bad in UNSAFE_OR_NON_EN_KEYWORDS):
                    continue

                ii = (pg.get("imageinfo") or [{}])[0]
                media_url = str(ii.get("url") or "").strip()
                desc_url = str(ii.get("descriptionurl") or media_url).strip()
                dur = float(ii.get("duration") or 0.0)
                sz = int(ii.get("size") or 0)
                if not media_url or sz > 200_000_000 or not (35.0 <= dur <= 1200.0):
                    continue

                ext = ii.get("extmetadata") or {}
                lic_short = str((ext.get("LicenseShortName") or {}).get("value") or "CC BY").strip()
                artist_raw = str((ext.get("Artist") or {}).get("value") or "Wikimedia Creator")
                artist = re.sub(r"<[^>]+>", "", artist_raw).strip()[:40] or "Wikimedia Creator"

                checked += 1
                print(f"[Wikimedia] Inspecting #{checked}/{max_checks}: '{title[:55]}' ({dur:.0f}s)")
                wav_tmp = os.path.join(work_dir, f"scan_wiki_{pageid}.wav")
                try:
                    entries = _transcribe_remote_audio_window(media_url, 0.0, min(360.0, dur - 1.0), wav_tmp)
                except Exception as e:
                    print(f"[Wikimedia] Skipped '{title[:35]}': {str(e)[:120]}")
                    continue
                finally:
                    if os.path.exists(wav_tmp):
                        os.remove(wav_tmp)

                results.append({
                    "source_platform": "wikimedia",
                    "video_id": f"wiki:{pageid}",
                    "url": desc_url,
                    "media_url": media_url,
                    "title": title,
                    "channel": artist,
                    "license": lic_short,
                    "duration": dur,
                    "entries": entries,
                })
        except Exception as e:
            print(f"[Wikimedia] Search error: {str(e)[:120]}")

    return results


# ==============================================================================
# المصدر 3: ديلي موشن (Dailymotion API — احتياطي للمقاطع الكوميدية القصيرة)
# ==============================================================================
def _discover_from_dailymotion(seen_ids: set, work_dir: str, max_checks: int = 3) -> list:
    results = []
    queries = list(config.DAILYMOTION_COMEDY_QUERIES)
    random.shuffle(queries)
    headers = {"User-Agent": config.HTTP_USER_AGENT}
    checked = 0

    for q in queries[:2]:
        if checked >= max_checks or results:
            break
        params = {
            "search": q,
            "channel": "fun",
            "language": "en",
            "fields": "id,title,url,duration,owner.screenname,explicit",
            "limit": 12,
        }
        try:
            print(f"[Dailymotion] Searching comedy clips: {q}")
            resp = requests.get(DAILYMOTION_API_URL, params=params, headers=headers, timeout=20)
            if resp.status_code != 200:
                continue
            items = resp.json().get("list") or []
            random.shuffle(items)

            for item in items:
                if checked >= max_checks or results:
                    break
                vid_id = str(item.get("id") or "").strip()
                title = str(item.get("title") or "").strip()
                dur = float(item.get("duration") or 0.0)
                if not vid_id or f"dm:{vid_id}" in seen_ids:
                    continue
                seen_ids.add(f"dm:{vid_id}")

                if item.get("explicit") or not (45.0 <= dur <= 600.0):
                    continue
                if any(bad in title.lower() for bad in UNSAFE_OR_NON_EN_KEYWORDS):
                    continue

                checked += 1
                page_url = str(item.get("url") or f"https://www.dailymotion.com/video/{vid_id}")
                print(f"[Dailymotion] Inspecting #{checked}/{max_checks}: '{title[:55]}' ({vid_id})")

                aud_tpl = os.path.join(work_dir, f"dm_aud_{vid_id}.%(ext)s")
                wav_tmp = os.path.join(work_dir, f"scan_dm_{vid_id}.wav")
                try:
                    dl = subprocess.run(
                        [
                            "yt-dlp", "-q", "--no-warnings", "--max-filesize", "16M",
                            "-f", "worstaudio/best[height<=480]", "-o", aud_tpl, page_url,
                        ],
                        capture_output=True, text=True, timeout=45,
                    )
                    dl_files = [
                        os.path.join(work_dir, fn)
                        for fn in os.listdir(work_dir)
                        if fn.startswith(f"dm_aud_{vid_id}.")
                    ]
                    if dl.returncode != 0 or not dl_files:
                        continue
                    entries = _transcribe_remote_audio_window(dl_files[0], 0.0, min(300.0, dur - 1.0), wav_tmp)
                except Exception as e:
                    print(f"[Dailymotion] Skipped {vid_id}: {str(e)[:120]}")
                    continue
                finally:
                    for fn in os.listdir(work_dir):
                        if fn.startswith(f"dm_aud_{vid_id}.") or fn == f"scan_dm_{vid_id}.wav":
                            try:
                                os.remove(os.path.join(work_dir, fn))
                            except Exception:
                                pass

                owner = str(item.get("owner.screenname") or "Dailymotion Creator").strip()[:36]
                results.append({
                    "source_platform": "dailymotion",
                    "video_id": f"dm:{vid_id}",
                    "url": page_url,
                    "media_url": page_url,
                    "title": title,
                    "channel": owner,
                    "license": "Standard / Transformative Edit",
                    "duration": dur,
                    "entries": entries,
                })
        except Exception as e:
            print(f"[Dailymotion] Search error: {str(e)[:120]}")

    return results


# ==============================================================================
# العقل المزدوج (صياد اللقطات المضحكة + مدقق الجودة وأمان تحقيق الدخل)
# ==============================================================================
def _build_transcript_window(entries: list, max_chars: int = 12500) -> str:
    lines = [f"[{int(round(s))}s] {txt}" for s, _, txt in entries]
    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return full_text

    start_idx = random.randint(min(4, len(lines) - 1), max(min(4, len(lines) - 1), len(lines) // 2))
    out = []
    size = 0
    for ln in lines[start_idx:]:
        if size + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out)


def _hunter_pick_funniest_clip(source_data: dict, transcript_chunk: str, recent_titles: list) -> dict:
    system_prompt = (
        "You are an elite viral YouTube Shorts Comedy Clip Editor (like Opus Clip's top human editor).\n"
        "Your job is to scan a timestamped transcript of a REAL English comedy video "
        "(stand-up comedy, crowd work, funny podcast, or improv comedy) and extract the SINGLE FUNNIEST, "
        "most self-contained, advertiser-friendly moment for YouTube Shorts.\n\n"
        "STRICT SELECTION & VIRALITY RULES:\n"
        "1. DURATION: (clip_end - clip_start) MUST be strictly between 22 and 38 seconds.\n"
        "2. SELF-CONTAINED JOKE: Must start right at the beginning of a clear setup sentence and end right AFTER the punchline + crowd laugh/reaction (never cut mid-word or mid-joke!).\n"
        "3. MONETIZATION SAFETY: Zero slurs, zero hate speech, zero graphic/sexual explicitness, zero heavy F-bomb profanity spam. Pick clean or PG-13 hilarious everyday humor (relationships, work, family, crowd work, relatable life).\n"
        "4. SCROLL-STOPPING HOOK: Write a short, punchy top 'hook_banner' (4 to 8 words max) that creates curiosity without spoiling the punchline.\n"
        "5. If the transcript has NO genuinely funny moment or is just boring talking/politics/lecture, set 'is_funny': false.\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Source Platform: {source_data['source_platform']}\n"
        f"Source Video Title: {source_data['title']}\n"
        f"Source Creator: {source_data['channel']} ({source_data['license']})\n"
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
        f"Source: {source_data['title']} by {source_data['channel']} ({source_data['source_platform']})\n"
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


def _evaluate_candidate_sources(candidates: list, recent_titles: list) -> dict:
    for src_data in candidates:
        chunk = _build_transcript_window(src_data["entries"])
        try:
            proposal = _hunter_pick_funniest_clip(src_data, chunk, recent_titles)
            if not proposal.get("is_funny", False):
                print(f"[Brain Hunter] Skipped {src_data['video_id']}: No strong standalone joke found.")
                continue

            c_start = max(0.0, float(proposal.get("clip_start", 0)))
            c_end = min(src_data["duration"], float(proposal.get("clip_end", 0)))
            c_dur = c_end - c_start
            if not (config.MIN_DURATION <= c_dur <= config.MAX_DURATION):
                print(f"[Brain Hunter] Skipped {src_data['video_id']}: Invalid clip duration ({c_dur:.1f}s).")
                continue

            c_start = max(0.0, round(c_start - 0.8, 2))
            c_end = min(src_data["duration"], round(c_end + 1.4, 2))
            if c_end - c_start > config.MAX_DURATION - 1.5:
                c_end = round(c_start + config.MAX_DURATION - 2.0, 2)

            clip_txt = _extract_segment_text(src_data["entries"], c_start, c_end)
            if len(clip_txt.split()) < 20:
                print(f"[Brain Hunter] Skipped {src_data['video_id']}: Clip transcript too sparse.")
                continue

            audit = _auditor_verify_clip(proposal, src_data, clip_txt)
            score = int(audit.get("brain_qa_score") or 0)
            if not audit.get("approved", False) or score < config.MIN_BRAIN_QA_SCORE:
                print(
                    f"[Monetization Auditor] Rejected {src_data['video_id']} "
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
            fp = str(proposal.get("topic_fingerprint") or re.sub(r"[^a-z0-9]", "_", src_data["video_id"])).strip()

            episode = {
                "source_platform": src_data["source_platform"],
                "source_video_id": src_data["video_id"],
                "source_url": src_data["url"],
                "media_url": src_data["media_url"],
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
                f"[Monetization Auditor] APPROVED ({src_data['source_platform']}) | Score={score}/10 | "
                f"Clip={c_start:.1f}s-{c_end:.1f}s ({episode['clip_duration']:.1f}s) | "
                f"Hook='{hook_banner}' | Notes: {episode['brain_qa_notes']}"
            )
            return episode
        except Exception as e:
            print(f"[Brain] Evaluation error on {src_data['video_id']}: {str(e)[:150]}")
    return None


def discover_and_select_comedy_clip(work_dir: str) -> dict:
    """
    محرك البحث متعدد المصادر (Internet Archive -> Wikimedia Commons -> Dailymotion):
    يبحث تلقائياً في المصادر المفتوحة الخالية من حظر الخوادم السحابية، ويستخرج أضحك لقطة معتمدة للربح.
    """
    history = load_history()
    seen_ids = {h.get("source_video_id") for h in history[-60:] if h.get("source_video_id")}
    seen_ids.update(_SESSION_SEEN_IDS)
    recent_titles = [h.get("title", "") for h in history[-10:] if h.get("title")]

    scan_dir = os.path.join(work_dir, "audio_scan_tmp")
    os.makedirs(scan_dir, exist_ok=True)

    # 1. المصدر الأساسي: أرشيف الإنترنت (رخص CC / Public Domain مفتوحة 100%)
    arch_cands = _discover_from_internet_archive(seen_ids, scan_dir, max_checks=4)
    _SESSION_SEEN_IDS.update(seen_ids)
    ep = _evaluate_candidate_sources(arch_cands, recent_titles)
    if ep:
        return ep

    # 2. المصدر الثاني: ويكيميديا كومنز (رخص CC حرة 100%)
    wiki_cands = _discover_from_wikimedia(seen_ids, scan_dir, max_checks=3)
    _SESSION_SEEN_IDS.update(seen_ids)
    ep = _evaluate_candidate_sources(wiki_cands, recent_titles)
    if ep:
        return ep

    # 3. المصدر الثالث: ديلي موشن (احتياطي للمقاطع الكوميدية)
    dm_cands = _discover_from_dailymotion(seen_ids, scan_dir, max_checks=3)
    _SESSION_SEEN_IDS.update(seen_ids)
    ep = _evaluate_candidate_sources(dm_cands, recent_titles)
    if ep:
        return ep

    raise RuntimeError(
        "Could not find a verified funny clip across Internet Archive, Wikimedia Commons, and Dailymotion."
    )
