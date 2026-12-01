import datetime
import json
import os
import random
import re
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
        "mode": episode.get("mode", ""),
        "animal": episode.get("animal", ""),
        "title": episode.get("title", ""),
        "source_platform": "pixabay_original_comedy",
        "source_video_id": episode.get("source_video_id", ""),
        "used_clip_ids": episode.get("used_clip_ids", []),
        "source_channel": episode.get("source_channel", "Pixabay"),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-120:], f, indent=2, ensure_ascii=False)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object in Groq response.")
    return json.loads(txt[s:e + 1])


def _call_groq_json(messages: list, temperature: float = 0.65) -> dict:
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
            last_err = f"{model_name} error: {str(e)[:120]}"
            print(f"[Brain] Groq note ({last_err})")

    raise RuntimeError(f"All Groq text models failed. Last error: {last_err}")


def _choose_next_mode(history: list) -> str:
    """يبدّل تلقائياً بين النوع الأول (دبلجة أفكار الحيوانات) والنوع الثاني (حقائق ومقارنات طريفة)."""
    if not history:
        return "pet_inner_thoughts"
    last_mode = str(history[-1].get("mode") or "")
    if last_mode == "pet_inner_thoughts":
        return "funny_animal_facts"
    return "pet_inner_thoughts"


def _collect_seen_clip_ids(history: list) -> set:
    seen = set()
    for h in history[-80:]:
        if h.get("source_video_id"):
            seen.add(str(h["source_video_id"]))
        for cid in (h.get("used_clip_ids") or []):
            seen.add(str(cid))
    return seen


# ==============================================================================
# بوابة السكانار الأولى: تدقيق السكربت والكوميديا والربح قبل الإنتاج
# ==============================================================================
def _audit_script_gate1(draft: dict, mode: str, recent_titles: list) -> dict:
    system_prompt = (
        "You are a ruthless Viral YouTube Shorts Comedy Editor & Monetization Auditor.\n"
        "Review this English animal comedy Short script and judge if it will actually hook US viewers "
        "in the first 1.5 seconds, keep them watching to the punchline, and pass YouTube Partner Program "
        "monetization (original, expressive, advertiser-friendly, zero robotic clichés).\n\n"
        "STRICT REJECTION RULES:\n"
        "1. Reject generic boring narration ('Cats are cute animals that love sleeping').\n"
        "2. Reject scripts with fewer than 45 words or more than 92 words (target 20-32 seconds spoken).\n"
        "3. Reject weak hooks or weak endings without a real comedic punchline.\n"
        "4. Reject any slurs, violence, cruelty, or repetitive topic from recent_titles.\n"
        "5. Polish 'hook_banner' (4 to 7 punchy words max, never spoil the punchline) and 'title' (under 56 chars).\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Mode: {mode}\n"
        f"Recent channel titles to avoid repeating: {recent_titles}\n"
        f"DRAFT JSON:\n{json.dumps(draft, ensure_ascii=False)}\n\n"
        "Return JSON:\n"
        "{\n"
        '  "approved": true or false,\n'
        '  "brain_qa_score": integer 1 to 10,\n'
        '  "title": "polished viral US title under 56 chars",\n'
        '  "hook_banner": "4 to 7 punchy words for top banner",\n'
        '  "description": "witty 1-sentence caption + #shorts #animals #funny #comedy",\n'
        '  "pinned_comment": "fun comment-bait question",\n'
        '  "critique": "brief 1-sentence verdict or exact fix needed if rejected"\n'
        "}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.25,
    )


# ==============================================================================
# النوع الأول: دبلجة أفكار الحيوانات (شاهد اللقطة بـ Vision أولاً ثم اكتب الدبلجة)
# ==============================================================================
def _build_pet_inner_thoughts(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    recent_animals = [str(h.get("animal") or "").lower() for h in history[-4:]]
    animal_pool = [a for a in config.PET_INNER_THOUGHTS_ANIMALS if a["animal"] not in recent_animals]
    if not animal_pool:
        animal_pool = list(config.PET_INNER_THOUGHTS_ANIMALS)
    random.shuffle(animal_pool)

    primary_clip, vision_obs = None, None
    chosen_animal = ""
    for entry in animal_pool[:4]:
        print(f"[Mode 1 / Pet Dubbing] Searching & visually inspecting '{entry['animal']}' clips on Pixabay...")
        clip, obs = media.find_verified_pet_clip(entry["animal"], entry["queries"], seen_ids, work_dir)
        if clip and obs:
            primary_clip, vision_obs = clip, obs
            chosen_animal = entry["animal"]
            break

    if not primary_clip or not vision_obs:
        raise RuntimeError("Mode 1 failed: no Vision-approved active pet clip found on Pixabay.")

    critique_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You are Dusty Dubs / RxCKSTxR-level Viral Pet Voiceover Comedy Writer for US YouTube Shorts.\n"
            "You are given the EXACT visual progression of a REAL animal video (Frames 1 to 4).\n"
            "Write a hilarious, fast-paced, first-person INNER MONOLOGUE spoken as the animal's dramatic, petty, "
            "or overconfident personality.\n\n"
            "STRICT RULES:\n"
            "1. Write EXACTLY 4 or 5 short beats that follow Frame 1 -> Frame 2 -> Frame 3 -> Frame 4 naturally.\n"
            "2. Total word count across all beats MUST be between 55 and 80 words (approx 22-30 seconds).\n"
            "3. Beat 1 MUST hook instantly in the first 1.5 seconds (no 'Hello guys', jump straight into the hilarious thought!).\n"
            "4. Final beat MUST deliver a sharp, unexpected comedic punchline and set 'is_punchline': true.\n"
            "5. Keep language 100% YouTube advertiser-friendly (PG/clean clever humor, zero profanity).\n"
            "6. Write natural spoken English with short punchy sentences (no stage directions like *laughs* or [pause]).\n"
            "Return ONLY valid JSON."
        )

        user_prompt = (
            f"VERIFIED VISUAL OBSERVATION OF THE VIDEO:\n{json.dumps(vision_obs, ensure_ascii=False)}\n"
            f"Recent titles to avoid: {recent_titles}\n"
            + (f"Fix this critique from previous draft: {critique_note}\n" if critique_note else "")
            + "\nReturn JSON with EXACT schema:\n"
            "{\n"
            '  "title": "Viral US Shorts title under 56 chars",\n'
            '  "hook_banner": "4 to 7 punchy words shown at top of screen",\n'
            '  "description": "Funny 1-sentence caption + #shorts #funnyanimals #pets #comedy",\n'
            '  "pinned_comment": "Relatable pet question to drive comments",\n'
            '  "topic_fingerprint": "3_word_unique_slug",\n'
            '  "beats": [\n'
            '    {"spoken_line": "Punchy first thought matching Frame 1...", "is_punchline": false},\n'
            '    {"spoken_line": "Escalating funny thought matching Frame 2...", "is_punchline": false},\n'
            '    {"spoken_line": "Dramatic twist matching Frame 3...", "is_punchline": false},\n'
            '    {"spoken_line": "Hilarious payoff punchline matching Frame 4!", "is_punchline": true}\n'
            "  ]\n"
            "}"
        )

        draft = _call_groq_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.72,
        )

        beats = draft.get("beats") or []
        total_words = sum(len(str(b.get("spoken_line") or "").split()) for b in beats)
        if not (4 <= len(beats) <= 6) or not (45 <= total_words <= 95):
            critique_note = f"Beat count ({len(beats)}) or word count ({total_words}) out of sweet spot (4-5 beats, 55-80 words)."
            print(f"[Gate 1] Retrying Mode 1 script ({attempt}/2): {critique_note}")
            continue

        audit = _audit_script_gate1(draft, "pet_inner_thoughts", recent_titles)
        score = int(audit.get("brain_qa_score") or 0)
        if audit.get("approved", False) and score >= config.MIN_BRAIN_QA_SCORE:
            print(f"[Gate 1] APPROVED Mode 1 script | Score={score}/10 | Words={total_words} | {audit.get('critique')}")
            desc = str(audit.get("description") or draft.get("description") or "").strip()
            if "#shorts" not in desc.lower():
                desc += " #shorts"
            return {
                "mode": "pet_inner_thoughts",
                "animal": chosen_animal,
                "title": str(audit.get("title") or draft.get("title")).strip()[:70],
                "hook_banner": " ".join(str(audit.get("hook_banner") or draft.get("hook_banner")).split()[:8]),
                "description": desc,
                "pinned_comment": str(audit.get("pinned_comment") or draft.get("pinned_comment") or "Would your pet do this?").strip(),
                "topic_fingerprint": str(draft.get("topic_fingerprint") or f"pet_{chosen_animal}").strip(),
                "beats": beats,
                "primary_clip": primary_clip,
                "source_video_id": primary_clip["pixabay_id"],
                "used_clip_ids": [primary_clip["pixabay_id"]],
                "source_url": primary_clip["page_url"],
                "source_channel": primary_clip["creator"],
                "source_license": "Pixabay Content License (Royalty-Free)",
                "brain_qa_score": score,
                "brain_qa_notes": str(audit.get("critique", "Approved")),
            }

        critique_note = str(audit.get("critique") or "Make the joke sharper and funnier.")
        print(f"[Gate 1] Rejected Mode 1 draft (score={score}/10): {critique_note}")

    raise RuntimeError("Gate 1 rejected all Mode 1 script drafts.")


# ==============================================================================
# النوع الثاني: حقائق ومقارنات طريفة عن الحيوانات (تقطيع سريع متزامن مع كل جملة)
# ==============================================================================
def _build_funny_animal_facts(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    recent_fps = {str(h.get("topic_fingerprint") or "").lower() for h in history[-12:]}
    themes = list(config.ANIMAL_FACTS_THEMES)
    random.shuffle(themes)
    theme = themes[0]

    critique_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You are a viral US YouTube Shorts Comedy Scriptwriter (like YourFactsBunny & FactZoid).\n"
            "Write a hilarious, snappy, high-retention script featuring funny animal facts or comedic animal comparisons.\n\n"
            "STRICT RULES:\n"
            "1. Structure into EXACTLY 5 or 6 ultra-tight beats (each beat = 10 to 15 words, total 60 to 85 words = 22-32s).\n"
            "2. Beat 1 MUST be an instant scroll-stopping hook ('Ever noticed why cats...' or 'Cat reflexes vs Turtle reflexes!').\n"
            "3. Every beat MUST specify:\n"
            "   - 'spoken_line': punchy, witty spoken English (NO stage directions or emojis).\n"
            "   - 'pixabay_query': 1 to 2 simple concrete visual words that ALWAYS exist on Pixabay (e.g. 'cat jumping', 'turtle walking', 'dog running', 'raccoon eating', 'penguin snow').\n"
            "   - 'fallback_query': 1 broad animal word (e.g. 'cat', 'turtle', 'dog').\n"
            "   - 'beat_badge': short 1-3 word uppercase visual label shown on screen (e.g. 'CAT: 0.02 SEC', 'TURTLE: 3 DAYS', or '' if none).\n"
            "   - 'is_punchline': true ONLY on the funniest final/payoff beat.\n"
            "4. Keep language 100% advertiser-friendly and genuinely funny.\n"
            "Return ONLY valid JSON."
        )

        user_prompt = (
            f"Comedy Theme Angle: {theme}\n"
            f"Recent titles to avoid repeating: {recent_titles}\n"
            f"Recent fingerprints to avoid: {list(recent_fps)}\n"
            + (f"Fix this critique from previous draft: {critique_note}\n" if critique_note else "")
            + "\nReturn JSON with EXACT schema:\n"
            "{\n"
            '  "primary_animal": "main animal featured",\n'
            '  "title": "Viral US Shorts title under 56 chars",\n'
            '  "hook_banner": "4 to 7 punchy words shown at top of screen",\n'
            '  "description": "Funny 1-sentence caption + #shorts #animals #facts #funny",\n'
            '  "pinned_comment": "Fun debate question for comments",\n'
            '  "topic_fingerprint": "3_word_unique_slug",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "pixabay_query": "cat jumping", "fallback_query": "cat", "beat_badge": "CAT REFLEX", "is_punchline": false}\n'
            "  ]\n"
            "}"
        )

        draft = _call_groq_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.70,
        )

        beats = draft.get("beats") or []
        total_words = sum(len(str(b.get("spoken_line") or "").split()) for b in beats)
        if not (5 <= len(beats) <= 6) or not (50 <= total_words <= 95):
            critique_note = f"Need 5-6 beats and 60-85 total words (got {len(beats)} beats, {total_words} words)."
            print(f"[Gate 1] Retrying Mode 2 script ({attempt}/2): {critique_note}")
            continue

        audit = _audit_script_gate1(draft, "funny_animal_facts", recent_titles)
        score = int(audit.get("brain_qa_score") or 0)
        if audit.get("approved", False) and score >= config.MIN_BRAIN_QA_SCORE:
            print(f"[Gate 1] APPROVED Mode 2 script | Score={score}/10 | Beats={len(beats)} | Words={total_words}")
            # بوابة الجودة الثانية: جلب ومطابقة فيديو HD لكل مشهد عبر OpenCV + Groq Vision
            beat_clips = media.find_verified_beat_clips(beats, seen_ids, work_dir)
            desc = str(audit.get("description") or draft.get("description") or "").strip()
            if "#shorts" not in desc.lower():
                desc += " #shorts"
            used_ids = [c["pixabay_id"] for c in beat_clips]
            return {
                "mode": "funny_animal_facts",
                "animal": str(draft.get("primary_animal") or "animals").lower(),
                "title": str(audit.get("title") or draft.get("title")).strip()[:70],
                "hook_banner": " ".join(str(audit.get("hook_banner") or draft.get("hook_banner")).split()[:8]),
                "description": desc,
                "pinned_comment": str(audit.get("pinned_comment") or draft.get("pinned_comment") or "Which animal wins this one?").strip(),
                "topic_fingerprint": str(draft.get("topic_fingerprint") or "funny_animal_facts").strip(),
                "beats": beats,
                "beat_clips": beat_clips,
                "source_video_id": used_ids[0],
                "used_clip_ids": used_ids,
                "source_url": beat_clips[0]["page_url"],
                "source_channel": "Pixabay Creators",
                "source_license": "Pixabay Content License (Royalty-Free)",
                "brain_qa_score": score,
                "brain_qa_notes": str(audit.get("critique", "Approved")),
            }

        critique_note = str(audit.get("critique") or "Make the comparison funnier and snappier.")
        print(f"[Gate 1] Rejected Mode 2 draft (score={score}/10): {critique_note}")

    raise RuntimeError("Gate 1 rejected all Mode 2 script drafts.")


def create_audited_episode(work_dir: str, force_mode: str = "") -> dict:
    history = load_history()
    seen_ids = _collect_seen_clip_ids(history)
    recent_titles = [h.get("title", "") for h in history[-12:] if h.get("title")]

    primary_mode = force_mode or _choose_next_mode(history)
    fallback_mode = "funny_animal_facts" if primary_mode == "pet_inner_thoughts" else "pet_inner_thoughts"

    try:
        print(f"[Brain] Selected production mode: {primary_mode}")
        if primary_mode == "pet_inner_thoughts":
            return _build_pet_inner_thoughts(work_dir, history, seen_ids, recent_titles)
        return _build_funny_animal_facts(work_dir, history, seen_ids, recent_titles)
    except Exception as e:
        print(f"[Brain] Primary mode '{primary_mode}' failed ({e}); switching to '{fallback_mode}'...")
        if fallback_mode == "pet_inner_thoughts":
            return _build_pet_inner_thoughts(work_dir, history, seen_ids, recent_titles)
        return _build_funny_animal_facts(work_dir, history, seen_ids, recent_titles)
