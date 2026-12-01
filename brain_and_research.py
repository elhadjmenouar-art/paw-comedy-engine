import datetime
import json
import os
import random
import re
import subprocess
import wave
import numpy as np
import requests
import config
import media_engine as media

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_SESSION_SEEN_IDS = set()

# قائمة سوداء للمحتوى غير الإنجليزي أو المنسوخ أو غير المناسب للإعلانات
UNSAFE_OR_NON_EN_KEYWORDS = (
    "nsfw", "18+", "uncensored", "explicit", "roast battle brutal",
    "fight", "knockout", "prank gone wrong violent", "injury", "blood",
    "political debate", "election", "politics", "news report", "lecture",
    "sermon", "church", "compilation", "try not to laugh",
    "hindi", "urdu", "tamil", "telugu", "punjabi", "kapil", "bollywood",
    "spanish", "español", "arabic", "french", "russian", "portuguese",
    "full special", "dvd rip", "kings of comedy", "def comedy jam", "comicstaan",
    "cartoon", "animation", "trailer",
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
        "source_platform": episode.get("source_platform", "youtube_cc"),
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


# ==============================================================================
# 1. البحث عبر واجهات Invidious & Piped المفتوحة (تجاوز حظر البحث على السحابة)
# ==============================================================================
def _search_invidious_cc(query: str) -> list:
    """يبحث عبر Invidious API بفلتر Creative Commons الأصلي."""
    instances = list(config.INVIDIOUS_INSTANCES)
    random.shuffle(instances)
    headers = {"User-Agent": config.HTTP_USER_AGENT}

    for base in instances[:4]:
        try:
            resp = requests.get(
                f"{base}/api/v1/search",
                params={
                    "q": query,
                    "type": "video",
                    "features": "creative_commons",
                    "sort_by": "relevance",
                },
                headers=headers,
                timeout=14,
            )
            if resp.status_code != 200:
                continue
            items = resp.json()
            if not isinstance(items, list):
                continue

            out = []
            for it in items:
                vid_id = str(it.get("videoId") or "").strip()
                title = str(it.get("title") or "").strip()
                dur = float(it.get("lengthSeconds") or 0.0)
                if not vid_id or len(vid_id) != 11:
                    continue
                if any(bad in title.lower() for bad in UNSAFE_OR_NON_EN_KEYWORDS):
                    continue
                if dur > 0 and not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                    continue
                out.append({
                    "id": vid_id,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                    "title": title,
                    "author": str(it.get("author") or "").strip(),
                    "duration": dur,
                })
            if out:
                print(f"[Discovery] Invidious ({base}) returned {len(out)} CC candidates.")
                return out
        except Exception as e:
            print(f"[Discovery] Invidious node {base} skipped: {str(e)[:90]}")
    return []


def _search_piped_cc(query: str) -> list:
    """يبحث عبر Piped API كمسار بحث احتياطي مفتوح."""
    instances = list(config.PIPED_INSTANCES)
    random.shuffle(instances)
    headers = {"User-Agent": config.HTTP_USER_AGENT}

    for base in instances[:4]:
        try:
            resp = requests.get(
                f"{base}/search",
                params={"q": f"{query} creative commons", "filter": "videos"},
                headers=headers,
                timeout=14,
            )
            if resp.status_code != 200:
                continue
            items = (resp.json() or {}).get("items") or []
            out = []
            for it in items:
                raw_u = str(it.get("url") or "")
                m = re.search(r"v=([A-Za-z0-9_-]{11})", raw_u)
                if not m:
                    continue
                vid_id = m.group(1)
                title = str(it.get("title") or "").strip()
                dur = float(it.get("duration") or 0.0)
                if any(bad in title.lower() for bad in UNSAFE_OR_NON_EN_KEYWORDS):
                    continue
                if dur > 0 and not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                    continue
                out.append({
                    "id": vid_id,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                    "title": title,
                    "author": str(it.get("uploaderName") or "").strip(),
                    "duration": dur,
                })
            if out:
                print(f"[Discovery] Piped ({base}) returned {len(out)} candidates.")
                return out
        except Exception as e:
            print(f"[Discovery] Piped node {base} skipped: {str(e)[:90]}")
    return []


def _verify_cc_and_get_streams(video_id: str) -> tuple:
    """
    يتحقق من رخصة Creative Commons عبر Invidious ثم Piped،
    ويستخرج روابط الصوت/الفيديو المباشرة إن توفرت لتسريع الفحص.
    """
    headers = {"User-Agent": config.HTTP_USER_AGENT}

    # 1. التحقق عبر Invidious
    inv_nodes = list(config.INVIDIOUS_INSTANCES)
    random.shuffle(inv_nodes)
    for base in inv_nodes[:3]:
        try:
            r = requests.get(f"{base}/api/v1/videos/{video_id}", headers=headers, timeout=14)
            if r.status_code != 200:
                continue
            data = r.json()
            lic = str(data.get("license") or "").strip()
            if "creative commons" not in lic.lower():
                return False, f"Not Creative Commons (license='{lic or 'Standard'}')", None
            if data.get("liveNow"):
                return False, "Skipped live stream.", None

            dur = float(data.get("lengthSeconds") or 0.0)
            if not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                return False, f"Duration {dur:.0f}s outside bounds.", None

            audio_urls = []
            for af in data.get("adaptiveFormats") or []:
                mtype = str(af.get("type") or "")
                if mtype.startswith("audio/") and af.get("url"):
                    audio_urls.append(af["url"])

            return True, "Verified CC via Invidious", {
                "video_id": video_id,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "title": str(data.get("title") or "").strip(),
                "channel": str(data.get("author") or "Creator").strip(),
                "license": lic,
                "duration": dur,
                "direct_audio_urls": audio_urls[:2],
            }
        except Exception:
            continue

    # 2. التحقق عبر Piped
    piped_nodes = list(config.PIPED_INSTANCES)
    random.shuffle(piped_nodes)
    for base in piped_nodes[:3]:
        try:
            r = requests.get(f"{base}/streams/{video_id}", headers=headers, timeout=14)
            if r.status_code != 200:
                continue
            data = r.json()
            lic = str(data.get("license") or "").strip()
            if "creative commons" not in lic.lower():
                return False, f"Not Creative Commons (license='{lic or 'Standard'}')", None
            if data.get("livestream"):
                return False, "Skipped live stream.", None

            dur = float(data.get("duration") or 0.0)
            if not (config.MIN_SOURCE_DURATION <= dur <= config.MAX_SOURCE_DURATION):
                return False, f"Duration {dur:.0f}s outside bounds.", None

            audio_urls = [
                s["url"] for s in (data.get("audioStreams") or [])
                if isinstance(s, dict) and s.get("url")
            ]
            return True, "Verified CC via Piped", {
                "video_id": video_id,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "title": str(data.get("title") or "").strip(),
                "channel": str(data.get("uploader") or "Creator").strip(),
                "license": lic,
                "duration": dur,
                "direct_audio_urls": audio_urls[:2],
            }
        except Exception:
            continue

    return False, "Metadata/license nodes unreachable for this video.", None


# ==============================================================================
# 2. كشف ذروات الضحك بالصوت + التفريغ المحلي عبر Faster-Whisper
# ==============================================================================
def _detect_laughter_peaks(wav_16k_path: str, time_offset: float = 0.0) -> list:
    """
    يحلّل طاقة الصوت (RMS) في نوافذ 0.5 ثانية لاكتشاف لحظات ضحك الجمهور وتفاعله الفعلي
    ويعيد قائمة الطوابع الزمنية بالثواني التي ارتفع فيها الضحك.
    """
    try:
        with wave.open(wav_16k_path, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if len(samples) < sr * 8:
            return []

        win_len = max(1, int(sr * 0.5))
        n_wins = len(samples) // win_len
        trimmed = samples[:n_wins * win_len].reshape(n_wins, win_len)
        rms = np.sqrt(np.mean(trimmed ** 2, axis=1))

        active = rms[rms > 180.0]
        if len(active) < 8:
            return []

        baseline = float(np.percentile(active, 55))
        threshold = max(baseline * 1.62, 850.0)

        peaks = []
        last_peak = -99.0
        for idx, val in enumerate(rms):
            t_sec = round(time_offset + idx * 0.5, 1)
            if val >= threshold and (t_sec - last_peak) >= 3.0:
                peaks.append(t_sec)
                last_peak = t_sec
        return peaks
    except Exception:
        return []


def _fetch_audio_and_transcribe(meta: dict, tmp_dir: str) -> tuple:
    """
    يجلب الصوت الخفيف عبر:
    1) خوادم Cobalt الوسيطة (وضع audio بدون كوكيز)
    2) روابط الصوت المباشرة من Piped/Invidious
    3) عملاء InnerTube (tv / visionos)
    ثم يحوّله إلى 16kHz WAV ويفرغه بـ Faster-Whisper مع رصد ذروات ضحك الجمهور.
    """
    video_id = meta["video_id"]
    video_url = meta["url"]
    dur = float(meta["duration"])
    scan_offset = 8.0 if dur <= 420.0 else float(random.randint(15, int(min(240, dur - 370))))
    scan_dur = min(360.0, max(50.0, dur - scan_offset - 2.0))

    wav_16k = os.path.join(tmp_dir, f"scan_{video_id}_16k.wav")
    audio_sources = []

    # المسار 1: الحصول على رابط صوت عبر Cobalt Relay Pool
    cobalt_audio_url = media.resolve_cobalt_stream_url(video_url, audio_only=True)
    if cobalt_audio_url:
        audio_sources.append(("cobalt_audio", cobalt_audio_url))

    # المسار 2: روابط الصوت المباشرة من Piped / Invidious
    for u in meta.get("direct_audio_urls") or []:
        audio_sources.append(("piped_invidious_audio", u))

    got_wav = False
    for src_name, stream_u in audio_sources:
        if os.path.exists(wav_16k):
            os.remove(wav_16k)
        cmd = [
            "ffmpeg", "-y",
            "-user_agent", config.HTTP_USER_AGENT,
            "-ss", f"{scan_offset:.2f}",
            "-i", stream_u,
            "-t", f"{scan_dur:.2f}",
            "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            wav_16k,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=55)
            if res.returncode == 0 and os.path.exists(wav_16k) and os.path.getsize(wav_16k) > 48_000:
                print(f"[AudioScan] Extracted 16kHz scan WAV via {src_name} for {video_id}")
                got_wav = True
                break
        except Exception:
            pass

    # المسار 3: احتياطي عبر yt-dlp InnerTube (tv / visionos)
    if not got_wav:
        aud_tpl = os.path.join(tmp_dir, f"it_aud_{video_id}.%(ext)s")
        for client in ("tv", "visionos", "mweb"):
            for fn in os.listdir(tmp_dir):
                if fn.startswith(f"it_aud_{video_id}."):
                    os.remove(os.path.join(tmp_dir, fn))
            dl_cmd = [
                "yt-dlp", "-q", "--no-warnings", "--no-playlist",
                "--max-filesize", "15M",
                "--extractor-args", f"youtube:player_client={client}",
                "-f", "worstaudio[ext=m4a]/worstaudio/bestaudio",
                "-o", aud_tpl,
                video_url,
            ]
            try:
                dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=45)
                files = [
                    os.path.join(tmp_dir, fn)
                    for fn in os.listdir(tmp_dir)
                    if fn.startswith(f"it_aud_{video_id}.")
                ]
                if dl.returncode == 0 and files:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-ss", f"{scan_offset:.2f}", "-i", files[0],
                            "-t", f"{scan_dur:.2f}", "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                            wav_16k,
                        ],
                        capture_output=True, text=True, timeout=35,
                    )
                    if os.path.exists(wav_16k) and os.path.getsize(wav_16k) > 48_000:
                        print(f"[AudioScan] Extracted 16kHz scan WAV via InnerTube ({client}) for {video_id}")
                        got_wav = True
                        break
            except Exception:
                pass

    if not got_wav:
        return False, "Could not stream/download audio via Cobalt, Piped, or InnerTube.", [], []

    try:
        model = media._get_whisper_model()
        segments, w_info = model.transcribe(wav_16k, beam_size=1, vad_filter=True)
        det_lang = str(getattr(w_info, "language", "en") or "en").lower()
        det_prob = float(getattr(w_info, "language_probability", 1.0) or 1.0)

        if det_lang != "en" or det_prob < 0.72:
            return False, f"Non-English speech detected ({det_lang}, prob={det_prob:.2f}).", [], []

        entries = []
        total_words = 0
        for seg in segments:
            txt = re.sub(r"\s+", " ", (seg.text or "")).strip()
            if not txt:
                continue
            entries.append((round(float(seg.start) + scan_offset, 2), round(float(seg.end) + scan_offset, 2), txt))
            total_words += len(txt.split())

        if len(entries) < 12 or total_words < 55:
            return False, f"Spoken dialogue too sparse ({len(entries)} segments, {total_words} words).", [], []

        laugh_peaks = _detect_laughter_peaks(wav_16k, time_offset=scan_offset)
        print(
            f"[AudioScan] Transcribed {len(entries)} segments ({total_words} words) | "
            f"Detected {len(laugh_peaks)} audience laugh/energy peaks"
        )
        return True, "OK", entries, laugh_peaks
    finally:
        for fn in os.listdir(tmp_dir):
            if video_id in fn:
                try:
                    os.remove(os.path.join(tmp_dir, fn))
                except Exception:
                    pass


def _build_transcript_window(entries: list, laugh_peaks: list, max_chars: int = 12500) -> str:
    """يدمج النص المفرّغ مع علامات ذروة ضحك الجمهور [AUDIENCE LAUGH PEAK] لمساعدة العقل المدبر."""
    lines = []
    for s, e, txt in entries:
        has_laugh = any((e - 0.5) <= pk <= (e + 2.8) for pk in laugh_peaks)
        tag = "  <-- [AUDIENCE LAUGH PEAK]" if has_laugh else ""
        lines.append(f"[{int(round(s))}s] {txt}{tag}")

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
        "Your job is to scan a timestamped transcript of a REAL Creative Commons English comedy video "
        "(stand-up comedy, crowd work, funny podcast, or improv comedy) and extract the SINGLE FUNNIEST, "
        "most self-contained, advertiser-friendly moment for YouTube Shorts.\n\n"
        "STRICT SELECTION & VIRALITY RULES:\n"
        "1. DURATION: (clip_end - clip_start) MUST be strictly between 22 and 38 seconds.\n"
        "2. ACOUSTIC LAUGH PRIORITY: Prioritize jokes that build up cleanly and end right AFTER a marked [AUDIENCE LAUGH PEAK] so viewers hear genuine human laughter!\n"
        "3. SELF-CONTAINED JOKE: Must start right at the beginning of a clear setup sentence and end right AFTER the punchline + crowd laugh/reaction (never cut mid-word or mid-joke!).\n"
        "4. MONETIZATION SAFETY: Zero slurs, zero hate speech, zero graphic/sexual explicitness, zero heavy F-bomb profanity spam. Pick clean or PG-13 hilarious everyday humor.\n"
        "5. SCROLL-STOPPING HOOK: Write a short, punchy top 'hook_banner' (4 to 8 words max) that creates curiosity without spoiling the punchline.\n"
        "6. If the transcript has NO genuinely funny moment, set 'is_funny': false.\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Source Video Title: {source_data['title']}\n"
        f"Source Creator: {source_data['channel']} ({source_data['license']})\n"
        f"Total Video Duration: {int(source_data['duration'])} seconds\n"
        f"Recent channel titles to avoid repeating: {recent_titles}\n\n"
        f"TIMESTAMPED TRANSCRIPT WITH AUDIO LAUGH PEAKS:\n{transcript_chunk}\n\n"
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
    يبحث عبر Invidious & Piped عن فيديوهات كوميديا إنجليزية مرخّصة (Creative Commons)،
    يجلب الصوت عبر Cobalt Relay، يرصد ذروات ضحك الجمهور، ويختار أضحك لقطة معتمدة للربح.
    """
    history = load_history()
    seen_ids = {h.get("source_video_id") for h in history[-60:] if h.get("source_video_id")}
    seen_ids.update(_SESSION_SEEN_IDS)
    recent_titles = [h.get("title", "") for h in history[-10:] if h.get("title")]

    queries = list(config.CC_COMEDY_QUERIES)
    random.shuffle(queries)
    scan_dir = os.path.join(work_dir, "audio_scan_tmp")
    os.makedirs(scan_dir, exist_ok=True)

    checked = 0
    max_checks = 6

    for q in queries[:4]:
        if checked >= max_checks:
            break

        print(f"[Research] Searching CC real comedy via open relays: '{q}'")
        cands = _search_invidious_cc(q)
        if not cands:
            cands = _search_piped_cc(q)
        random.shuffle(cands)

        for cand in cands:
            if checked >= max_checks:
                break
            vid_id = cand["id"]
            if vid_id in seen_ids:
                continue
            seen_ids.add(vid_id)
            _SESSION_SEEN_IDS.add(vid_id)

            checked += 1
            print(f"[Research] Inspecting CC candidate #{checked}/{max_checks}: '{cand['title'][:55]}' ({vid_id})")

            ok_meta, msg_meta, meta = _verify_cc_and_get_streams(vid_id)
            if not ok_meta or not meta:
                print(f"[Research] Skipped {vid_id}: {msg_meta}")
                continue

            print(
                f"[Research] VERIFIED CC VIDEO: '{meta['title'][:55]}' | "
                f"Creator: {meta['channel']} | Duration: {meta['duration']:.0f}s"
            )

            ok_aud, msg_aud, entries, laugh_peaks = _fetch_audio_and_transcribe(meta, scan_dir)
            if not ok_aud:
                print(f"[Research] Skipped {vid_id}: {msg_aud}")
                continue

            chunk = _build_transcript_window(entries, laugh_peaks)
            try:
                proposal = _hunter_pick_funniest_clip(meta, chunk, recent_titles)
                if not proposal.get("is_funny", False):
                    print(f"[Brain Hunter] Skipped {vid_id}: No strong standalone funny moment found.")
                    continue

                c_start = max(0.0, float(proposal.get("clip_start", 0)))
                c_end = min(meta["duration"], float(proposal.get("clip_end", 0)))
                c_dur = c_end - c_start
                if not (config.MIN_DURATION <= c_dur <= config.MAX_DURATION):
                    print(f"[Brain Hunter] Skipped {vid_id}: Invalid clip duration ({c_dur:.1f}s).")
                    continue

                # هامش أمان لالتقاط بداية الجملة وضحك الجمهور كاملاً
                c_start = max(0.0, round(c_start - 0.8, 2))
                c_end = min(meta["duration"], round(c_end + 1.5, 2))
                if c_end - c_start > config.MAX_DURATION - 1.5:
                    c_end = round(c_start + config.MAX_DURATION - 2.0, 2)

                clip_txt = _extract_segment_text(entries, c_start, c_end)
                if len(clip_txt.split()) < 20:
                    print(f"[Brain Hunter] Skipped {vid_id}: Clip transcript too sparse.")
                    continue

                audit = _auditor_verify_clip(proposal, meta, clip_txt)
                score = int(audit.get("brain_qa_score") or 0)
                if not audit.get("approved", False) or score < config.MIN_BRAIN_QA_SCORE:
                    print(
                        f"[Monetization Auditor] Rejected {vid_id} "
                        f"(score={score}/10): {audit.get('brain_qa_notes', 'not funny enough')}"
                    )
                    continue

                punch_abs = float(proposal.get("punchline_sec") or (c_start + (c_end - c_start) * 0.72))
                punch_rel = max(3.0, min((c_end - c_start) - 2.0, punch_abs - c_start))

                hook_banner = " ".join(
                    str(audit.get("hook_banner") or proposal.get("hook_banner") or "Wait for the punchline").strip().split()[:9]
                )
                title = str(audit.get("title") or proposal.get("title") or meta["title"]).strip()[:70]
                desc = str(audit.get("description") or proposal.get("description") or f"{title} #shorts #comedy #funny").strip()
                if "#shorts" not in desc.lower():
                    desc = f"{desc} #shorts"
                credit_line = f"\n\nSource: {meta['channel']} ({meta['license']}) - {meta['url']}"
                if meta["url"] not in desc:
                    desc = desc + credit_line

                pinned = str(audit.get("pinned_comment") or proposal.get("pinned_comment") or "Rate this joke from 1 to 10!").strip()
                fp = str(proposal.get("topic_fingerprint") or f"cc_{vid_id}").strip()

                episode = {
                    "source_platform": "youtube_cc_cobalt",
                    "source_video_id": vid_id,
                    "source_url": meta["url"],
                    "media_url": meta["url"],
                    "source_title": meta["title"],
                    "source_channel": meta["channel"],
                    "source_license": meta["license"],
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
                print(f"[Brain] Evaluation error on {vid_id}: {str(e)[:150]}")

    raise RuntimeError(
        "Could not find a verified Creative Commons funny clip across open relay nodes."
    )
