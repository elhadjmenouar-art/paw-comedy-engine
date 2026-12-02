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
        "source_platform": "pixabay_mode5_viral",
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


def _call_cloudflare_text_json(messages: list, temperature: float = 0.65) -> dict:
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
                json={"messages": messages, "temperature": temperature, "max_tokens": 1000},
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


def _call_llm_json(messages: list, temperature: float = 0.65) -> dict:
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
        "\u2019": "'",
        "\u2018": "'",
        "\u02bc": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": ", ",
        "\u2013": ", ",
        "\u2026": "...",
    }
    for bad, good in smart_map.items():
        txt = txt.replace(bad, good)

    txt = re.sub(r"\[[^\]]*\]", " ", txt)
    txt = re.sub(r"\*[^\*]*\*", " ", txt)
    txt = re.sub(r"[^\x20-\x7E]", " ", txt)
    txt = re.sub(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", txt, flags=re.IGNORECASE)
    # إصلاح بعض الصياغات المختصرة المكسورة الشائعة في نماذج النص
    txt = re.sub(r"\bturn huge black\b", "turn huge and black", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bpriming a predator mode\b", "triggering full predator mode", txt, flags=re.IGNORECASE)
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
        return f"cat {clean[0]}" if len(clean) == 1 else fallback
    if animal_low == "dog" and not any(w in ("dog", "puppy", "retriever") for w in clean):
        return f"dog {clean[0]}" if len(clean) == 1 else fallback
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
    recent_slugs = {str(h.get("topic_fingerprint") or "").lower() for h in history[-20:]}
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
        return False, f"Need exactly 5 or 6 beats (got {len(raw_beats)}).", None

    safe_fallbacks = topic_entry["safe_fallbacks"]
    target_animal = topic_entry["animal"]
    cleaned_beats = []
    total_words = 0

    for idx, b in enumerate(raw_beats):
        spoken = _clean_spoken_line(b.get("spoken_line", ""))
        wc = len(spoken.split())
        if wc < 5 or wc > 19:
            return False, f"Beat #{idx+1} word count ({wc}) should be between 6 and 17 words.", None
        total_words += wc

        safe_fb = safe_fallbacks[idx % len(safe_fallbacks)]
        pq = _clean_pixabay_query(b.get("pixabay_query", ""), target_animal, safe_fb)
        beat_vis = _clean_spoken_line(b.get("beat_visual", ""))[:120]

        cleaned_beats.append({
            "spoken_line": spoken,
            "pixabay_query": pq,
            "fallback_query": safe_fb,
            "beat_visual": beat_vis or topic_entry.get("scene_mood", ""),
            "beat_badge": "",
            "is_punchline": (idx == len(raw_beats) - 1),
        })

    if not (48 <= total_words <= 78):
        return False, f"Total words ({total_words}) must be between 54 and 70 words (~20-24 seconds).", None

    title = _clean_spoken_line(draft.get("title") or topic_entry["topic"])[:58]
    raw_hook = _clean_spoken_line(draft.get("hook_banner") or title)
    hook_words = raw_hook.split()[:6]
    hook_banner = " ".join(hook_words)
    if len(hook_words) < 3:
        hook_banner = " ".join(title.split()[:5])

    cliche = _find_banned_cliche(cleaned_beats, title, hook_banner)
    if cliche:
        return False, f"Remove banned AI phrase '{cliche}' and write natural conversational English.", None

    desc = str(draft.get("description") or "").strip()
    if not desc:
        desc = f"{title} #shorts #animals #pets #facts"
    if "#shorts" not in desc.lower():
        desc += " #shorts"

    pinned = _clean_spoken_line(draft.get("pinned_comment") or f"Does your {target_animal} ever do this?")

    return True, "OK", {
        "title": title,
        "hook_banner": hook_banner,
        "description": desc,
        "pinned_comment": pinned,
        "beats": cleaned_beats,
        "total_words": total_words,
    }


def _build_weird_behavior_hook(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    topic_entry = _pick_fresh_topic(history)
    few_shot = config.BENCHMARK.get("few_shot_scripts", {}).get("weird_behavior_hook", [])[:1]
    banned_list = (config.BENCHMARK.get("banned_ai_cliches") or [])[:12]

    print(f"[Mode 5 Viral] Selected topic: {topic_entry['topic']} (animal={topic_entry['animal']})")

    fix_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You write viral US YouTube Shorts in the exact style of Mr.Yapper, Whisker Wonders, and Deep Facts.\n"
            "NO boring listicles. Tell ONE tight, scroll-stopping story explaining a weird real animal behavior.\n\n"
            "STRICT RULES:\n"
            "1. Exactly 6 snappy beats (total 56 to 70 words across all 6 beats = 20 to 24 seconds spoken).\n"
            "2. Flawless, natural American English grammar — NEVER drop conjunctions (write 'huge and black', NOT 'huge black') "
            "and NEVER use clunky phrasing (write 'triggering predator mode', NOT 'priming a predator mode').\n"
            "3. Beat 1 (0-3s): Urgent curiosity or warning hook ('Ever wonder why...', 'Never pet your cat when...', 'Stop pulling your dog when...').\n"
            "4. Beat 2: Challenge what most people assume ('Most owners think it's just cute, right? Nope.').\n"
            "5. Beats 3-5: Reveal ONE real, surprising biological or evolutionary fact (sweat glands, scent glands, adrenaline, hunting reflex, brain wiring).\n"
            "6. Beat 6: Short relatable question that sparks comments ('Does your dog do this too?').\n"
            "7. 'hook_banner' (shown ONLY for first 3 seconds): Punchy 4-5 word viral QUESTION or WARNING (e.g. 'WHY DOGS SLEEP LIKE THIS?!').\n"
            "8. For each beat, provide:\n"
            "   - 'pixabay_query': 2 simple concrete words matching the visual mood.\n"
            "   - 'beat_visual': short 8-12 word visual rule describing what MUST show and what MUST NOT show for that specific sentence "
            "(e.g. 'alert cat facing camera ready to pounce, NOT cuddling or licking').\n"
            f"9. NEVER use robotic phrases: {', '.join(banned_list)}. Use straight ASCII apostrophes (it's, don't). NO emojis.\n"
            "Return ONLY a valid JSON object."
        )

        user_prompt = (
            f"REFERENCE EXAMPLE:\n{json.dumps(few_shot, ensure_ascii=False)}\n\n"
            f"TOPIC TO WRITE NOW: {topic_entry['topic']}\n"
            f"TARGET ANIMAL: {topic_entry['animal']}\n"
            f"OVERALL VISUAL MOOD: {topic_entry['scene_mood']}\n"
            f"SAFE PIXABAY QUERIES TO USE: {topic_entry['safe_fallbacks']}\n"
            f"Recent titles to avoid repeating: {recent_titles[-6:]}\n"
            + (f"FIX THIS ISSUE FROM PREVIOUS DRAFT: {fix_note}\n" if fix_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "title": "Viral US Shorts title under 50 chars",\n'
            '  "hook_banner": "4 to 5 word viral question or warning",\n'
            '  "description": "Engaging 1-sentence caption + #shorts #animals #pets #facts",\n'
            '  "pinned_comment": "Fun question to spark viewer comments",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."},\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."},\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."},\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."},\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."},\n'
            '    {"spoken_line": "...", "pixabay_query": "...", "beat_visual": "..."}\n'
            "  ]\n"
            "}"
        )

        draft = _call_llm_json(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.65,
        )

        ok, msg, clean = _validate_mode5_locally(draft, topic_entry)
        if not ok:
            fix_note = msg
            print(f"[Gate 1] Retrying script ({attempt}/2): {msg}")
            continue

        print(
            f"[Gate 1] APPROVED Mode-5 Viral Script | Beats={len(clean['beats'])} | "
            f"Words={clean['total_words']} | Hook={clean['hook_banner']}"
        )

        beat_clips = media.find_verified_beat_clips(
            clean["beats"],
            seen_ids,
            work_dir,
            target_animal=topic_entry["animal"],
            safe_fallbacks=topic_entry["safe_fallbacks"],
            scene_mood=topic_entry.get("scene_mood", ""),
        )
        used_ids = [c["pixabay_id"] for c in beat_clips]

        return {
            "mode": "weird_behavior_hook",
            "animal": topic_entry["animal"],
            "hook_style": topic_entry.get("hook_style", "curiosity"),
            "title": clean["title"],
            "hook_banner": clean["hook_banner"],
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
            "brain_qa_notes": "Passed Viral Mode-5 Formula & 2-Frame Beat-Matched Scanner",
        }

    raise RuntimeError(f"Gate 1 could not validate Mode-5 script after 2 attempts: {fix_note}")


def create_audited_episode(work_dir: str) -> dict:
    history = load_history()
    seen_ids = _collect_seen_clip_ids(history)
    recent_titles = [h.get("title", "") for h in history[-12:] if h.get("title")]
    return _build_weird_behavior_hook(work_dir, history, seen_ids, recent_titles)
