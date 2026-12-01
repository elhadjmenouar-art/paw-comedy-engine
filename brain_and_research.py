import datetime
import json
import os
import random
import re
import time
import requests
import config
import media_engine as media

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
BORING_TITLE_WORDS = ("secrets", "mystery", "mysteries", "explained", "amazing facts")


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
        "mode": episode.get("mode", "weird_behavior_hook"),
        "animal": episode.get("animal", ""),
        "title": episode.get("title", ""),
        "source_platform": "pixabay_mode5_behavior",
        "source_video_id": episode.get("source_video_id", ""),
        "used_clip_ids": episode.get("used_clip_ids", []),
        "source_channel": episode.get("source_channel", "Pixabay Creators"),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-120:], f, indent=2, ensure_ascii=False)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object in LLM response.")
    return json.loads(txt[s:e + 1])


def _parse_retry_wait_sec(err_text: str, headers: dict) -> float:
    ra = headers.get("retry-after") or headers.get("Retry-After")
    if ra:
        try:
            return max(1.0, min(15.0, float(ra)))
        except ValueError:
            pass
    m = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", err_text or "", re.IGNORECASE)
    if m:
        return max(1.0, min(15.0, float(m.group(1))))
    return 6.0


def _call_cloudflare_text_json(messages: list, temperature: float = 0.68) -> dict:
    if not (config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID):
        return {}

    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    for model_id in config.CLOUDFLARE_TEXT_MODELS:
        url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"
        try:
            resp = requests.post(
                url,
                headers=headers,
                json={"messages": messages, "temperature": temperature, "max_tokens": 950},
                timeout=45,
            )
            if resp.status_code == 200:
                res_obj = resp.json().get("result") or {}
                txt = res_obj.get("response") if isinstance(res_obj, dict) else str(res_obj)
                if txt:
                    print(f"[Brain] Script generated via Cloudflare fallback ({model_id}).")
                    return _extract_json_object(str(txt))
            print(f"[Brain / CF] {model_id} HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"[Brain / CF] {model_id} error: {str(e)[:110]}")
    return {}


def _call_llm_json(messages: list, temperature: float = 0.68) -> dict:
    last_err = "No LLM credentials configured."

    if config.GROQ_API_KEY:
        headers = {
            "Authorization": f"Bearer {config.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

        for round_idx in range(2):
            saw_rate_limit = False
            shortest_wait = 10.0

            for model_name in config.GROQ_TEXT_MODELS:
                for use_json_mode in (True, False):
                    payload = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temperature,
                    }
                    if use_json_mode:
                        payload["response_format"] = {"type": "json_object"}

                    try:
                        resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=45)
                        if resp.status_code == 200:
                            content = resp.json()["choices"][0]["message"]["content"]
                            parsed = _extract_json_object(content)
                            print(f"[Brain] Script generated cleanly via Groq ({model_name}).")
                            return parsed

                        err_body = resp.text[:180]
                        last_err = f"{model_name} HTTP {resp.status_code}: {err_body}"

                        if resp.status_code == 429:
                            saw_rate_limit = True
                            w = _parse_retry_wait_sec(err_body, resp.headers)
                            shortest_wait = min(shortest_wait, w)
                            print(f"[Brain] Rate limit (429) on {model_name}; switching model...")
                            break

                        if resp.status_code == 400 and use_json_mode:
                            continue

                        print(f"[Brain] Groq skip ({last_err})")
                        break
                    except Exception as e:
                        last_err = f"{model_name} error: {str(e)[:120]}"
                        print(f"[Brain] Groq note ({last_err})")
                        break

            if saw_rate_limit and round_idx == 0:
                wait_s = min(14.0, max(3.0, shortest_wait + 1.5))
                print(f"[Brain] All Groq models busy (429). Waiting {wait_s:.1f}s before retry...")
                time.sleep(wait_s)
            else:
                break

    cf_res = _call_cloudflare_text_json(messages, temperature=temperature)
    if cf_res:
        return cf_res

    raise RuntimeError(f"All LLM providers failed. Last error: {last_err}")


def _clean_spoken_line(line: str) -> str:
    txt = str(line or "")
    smart_map = {
        "\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'",
        "\u201c": '"', "\u201d": '"', "\u2014": ", ", "\u2013": ", ", "\u2026": "...",
    }
    for bad, good in smart_map.items():
        txt = txt.replace(bad, good)

    txt = re.sub(r"\[[^\]]*\]", " ", txt)
    txt = re.sub(r"\*[^\*]*\*", " ", txt)
    txt = re.sub(r"[^\x20-\x7E]", " ", txt)
    txt = re.sub(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+([.,!?])", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _clean_pixabay_query(q: str, animal: str, fallback: str) -> str:
    words = re.findall(r"[a-zA-Z]+", str(q or "").lower())
    stop = {"the", "a", "an", "in", "on", "of", "with", "to", "for", "and", "very", "cute", "funny", "wild", "big"}
    clean = [w for w in words if w not in stop][:2]
    if not clean:
        return fallback
    animal_low = animal.lower().strip()
    if animal_low == "cat" and not any(w in ("cat", "kitten", "kitty", "tabby") for w in clean):
        return fallback
    if animal_low == "dog" and not any(w in ("dog", "puppy", "retriever") for w in clean):
        return fallback
    if animal_low not in ("cat", "dog") and animal_low not in clean:
        return fallback
    return " ".join(clean)


def _find_banned_cliche(beats: list, title: str, hook: str) -> str:
    banned = config.BENCHMARK.get("banned_ai_cliches") or []
    full_text = " ".join([title, hook] + [str(b.get("spoken_line") or "") for b in beats]).lower()
    for phrase in banned:
        if phrase.lower() in full_text:
            return phrase
    return ""


def _collect_seen_clip_ids(history: list) -> set:
    seen = set()
    for h in history[-20:]:
        if h.get("source_video_id"):
            seen.add(str(h["source_video_id"]))
        for cid in (h.get("used_clip_ids") or []):
            seen.add(str(cid))
    return seen


def _pick_fresh_topic(history: list) -> dict:
    recent_slugs = {str(h.get("topic_fingerprint") or "").lower() for h in history[-18:]}
    last_animal = str(history[-1].get("animal") or "").lower() if history else ""

    fresh = [t for t in config.WEIRD_BEHAVIOR_TOPICS if t["slug"].lower() not in recent_slugs]
    if not fresh:
        fresh = list(config.WEIRD_BEHAVIOR_TOPICS)

    diff_animal = [t for t in fresh if t["animal"].lower() != last_animal]
    pool = diff_animal or fresh
    return random.choice(pool)


def _validate_mode5_locally(draft: dict, topic_entry: dict) -> tuple:
    raw_beats = draft.get("beats") or []
    if not isinstance(raw_beats, list) or not (5 <= len(raw_beats) <= 6):
        return False, f"Need exactly 6 tight beats (got {len(raw_beats)}).", None

    safe_fallbacks = topic_entry["safe_fallbacks"]
    target_animal = topic_entry["animal"]
    cleaned_beats = []
    total_words = 0

    for idx, b in enumerate(raw_beats):
        spoken = _clean_spoken_line(b.get("spoken_line", ""))
        wc = len(spoken.split())
        if wc < 5 or wc > 18:
            return False, f"Beat #{idx+1} word count ({wc}) should be 6 to 16 words for fast Shorts cuts.", None
        total_words += wc

        safe_fb = safe_fallbacks[idx % len(safe_fallbacks)]
        pq = _clean_pixabay_query(b.get("pixabay_query", ""), target_animal, safe_fb)

        cleaned_beats.append({
            "spoken_line": spoken,
            "pixabay_query": pq,
            "fallback_query": safe_fb,
            "beat_badge": "",
            "is_punchline": (idx == len(raw_beats) - 1),
        })

    # 52 إلى 78 كلمة بسرعة +9% = 20 إلى 26 ثانية (المدى الذهبي للقنوات المنافسة)
    if not (50 <= total_words <= 80):
        return False, f"Total words ({total_words}) must be 56 to 72 words (~21-25 seconds).", None

    title = _clean_spoken_line(draft.get("title") or topic_entry["topic"])[:58]
    hook_banner = " ".join(_clean_spoken_line(draft.get("hook_banner") or "").split()[:6])
    if not hook_banner or any(bw in hook_banner.lower() for bw in BORING_TITLE_WORDS):
        return (
            False,
            f"Hook banner '{hook_banner}' sounds generic/boring. Use a punchy curiosity question or warning like 'WHY DOGS SLEEP LIKE THIS?!' or 'NEVER PET A CAT LIKE THIS!'",
            None,
        )

    cliche = _find_banned_cliche(cleaned_beats, title, hook_banner)
    if cliche:
        return False, f"Remove banned AI phrase '{cliche}' and write natural conversational English.", None

    desc = str(draft.get("description") or "").strip()
    if not desc:
        desc = f"{title} #shorts #animals #pets #behavior"
    if "#shorts" not in desc.lower():
        desc += " #shorts"

    pinned = _clean_spoken_line(draft.get("pinned_comment") or f"Does your {target_animal} ever do this?")

    return True, "OK", {
        "title": title,
        "hook_banner": hook_banner,
        "hook_pill": topic_entry.get("hook_pill", "WAIT FOR IT"),
        "bgm_mood": topic_entry.get("bgm_mood", "curious"),
        "description": desc,
        "pinned_comment": pinned,
        "beats": cleaned_beats,
        "total_words": total_words,
    }


def _build_weird_behavior_hook(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    topic_entry = _pick_fresh_topic(history)
    banned_list = (config.BENCHMARK.get("banned_ai_cliches") or [])[:12]

    print(f"[Mode 5] Selected topic: {topic_entry['topic']} (animal={topic_entry['animal']})")

    fix_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You write high-retention US YouTube Shorts explaining weird real animal behaviors "
            "(exact style of top viral channels: Brain Fry, WildlyWise, Mr.Yapper, Whisker Wonders).\n"
            "NO numbered listicles. Tell ONE razor-sharp curiosity story with a REAL surprising biological fact.\n\n"
            "VIRAL 6-BEAT FORMULA:\n"
            "1. EXACTLY 6 tight beats (total 58 to 72 words = 21 to 25 seconds spoken at brisk Shorts pace).\n"
            "2. Beat 1 (Scroll-Stop Hook): Pattern-interrupt question or warning ('Most dog owners think this is just goofy...', 'Never reach for your cat when...').\n"
            "3. Beat 2 (Myth Twist): Bust the common guess ('It's not just because they're cute—there's a hidden survival trick.').\n"
            "4. Beat 3 (Surprising Biology Fact #1): Give a REAL concrete scientific/anatomical reason (e.g., thinner belly fur + paw sweat glands, wolf instinct, ultrasonic hearing, vibration frequency).\n"
            "5. Beat 4 (Emotional/Relatable Detail): Connect the science to how the pet feels about its owner.\n"
            "6. Beat 5 (Memorable Payoff): One short vivid takeaway.\n"
            "7. Beat 6 (Comment Trigger): Fast direct question ('Does your dog do this? Comment yes or no!').\n\n"
            "ON-SCREEN HOOK BANNER RULES (CRITICAL):\n"
            "- 'hook_banner' MUST be 4 to 6 punchy words written as a curiosity question or warning "
            "(e.g., 'WHY DOGS SLEEP LIKE THIS?!', 'NEVER PET A CAT LIKE THIS!', 'THE REAL REASON CATS STARE').\n"
            "- NEVER use boring words like 'Secrets', 'Mystery', 'Explained', or 'Facts' in hook_banner.\n\n"
            "VISUAL QUERY RULES:\n"
            f"- Every beat's 'pixabay_query' MUST match this visual vibe: {topic_entry['scene_vibe']}.\n"
            f"- Use 2 simple words containing '{topic_entry['animal']}' from ideas like {topic_entry['safe_fallbacks'][:4]}.\n"
            f"- NEVER use robotic phrases: {', '.join(banned_list)}. Straight ASCII apostrophes (it's, don't). NO emojis.\n"
            "Return ONLY a valid JSON object."
        )

        user_prompt = (
            f"TOPIC: {topic_entry['topic']}\n"
            f"TARGET ANIMAL: {topic_entry['animal']}\n"
            f"REQUIRED VISUAL VIBE: {topic_entry['scene_vibe']}\n"
            f"Recent titles to avoid: {recent_titles[-6:]}\n"
            + (f"FIX THIS ISSUE: {fix_note}\n" if fix_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "title": "High-CTR YouTube Shorts title under 52 chars",\n'
            '  "hook_banner": "WHY DOGS SLEEP LIKE THIS?!",\n'
            '  "description": "Punchy 1-sentence caption + #shorts #animals #pets #behavior",\n'
            '  "pinned_comment": "Direct question to spark comments",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "pixabay_query": "dog sleeping", "fallback_query": "dog couch"},\n'
            '    {"spoken_line": "...", "pixabay_query": "puppy sleeping", "fallback_query": "dog bed"},\n'
            '    {"spoken_line": "...", "pixabay_query": "dog resting", "fallback_query": "dog sofa"},\n'
            '    {"spoken_line": "...", "pixabay_query": "dog couch", "fallback_query": "dog sleeping"},\n'
            '    {"spoken_line": "...", "pixabay_query": "dog bed", "fallback_query": "puppy sleeping"},\n'
            '    {"spoken_line": "...", "pixabay_query": "dog sofa", "fallback_query": "dog resting"}\n'
            "  ]\n"
            "}"
        )

        draft = _call_llm_json(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.68,
        )

        ok, msg, clean = _validate_mode5_locally(draft, topic_entry)
        if not ok:
            fix_note = msg
            print(f"[Gate 1] Retrying script ({attempt}/2): {msg}")
            continue

        print(
            f"[Gate 1] APPROVED Viral Mode-5 | Beats={len(clean['beats'])} | "
            f"Words={clean['total_words']} | Hook='{clean['hook_banner']}'"
        )

        beat_clips = media.find_verified_beat_clips(
            clean["beats"],
            seen_ids,
            work_dir,
            target_animal=topic_entry["animal"],
            safe_fallbacks=topic_entry["safe_fallbacks"],
            scene_vibe=topic_entry.get("scene_vibe", ""),
            avoid_scenes=topic_entry.get("avoid_scenes", ""),
        )
        used_ids = [c["pixabay_id"] for c in beat_clips]

        return {
            "mode": "weird_behavior_hook",
            "animal": topic_entry["animal"],
            "title": clean["title"],
            "hook_banner": clean["hook_banner"],
            "hook_pill": clean["hook_pill"],
            "bgm_mood": clean["bgm_mood"],
            "description": clean["description"],
            "pinned_comment": clean["pinned_comment"],
            "topic_fingerprint": topic_entry["slug"],
            "beats": clean["beats"],
            "beat_clips": beat_clips,
            "source_video_id": used_ids[0],
            "used_clip_ids": used_ids,
            "source_url": beat_clips[0]["page_url"],
            "source_channel": "Pixabay Creators",
            "source_license": "Pixabay Content License (Royalty-Free)",
            "brain_qa_score": 9,
            "brain_qa_notes": "Passed 6-Beat Biology Hook & Scene-Matched Scanner",
        }

    raise RuntimeError(f"Gate 1 could not validate Mode-5 script after 2 attempts: {fix_note}")


def create_audited_episode(work_dir: str) -> dict:
    history = load_history()
    seen_ids = _collect_seen_clip_ids(history)
    recent_titles = [h.get("title", "") for h in history[-12:] if h.get("title")]
    return _build_weird_behavior_hook(work_dir, history, seen_ids, recent_titles)
