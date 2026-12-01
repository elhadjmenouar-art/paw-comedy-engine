import datetime
import json
import os
import random
import re
import requests
import config
import media_engine as media

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
ROTATION_MODES = ["mashup_pet_dubbing", "weird_behavior_hook", "active_single_dub"]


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
        "source_platform": "pixabay_benchmark_comedy",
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


def _call_groq_json(messages: list, temperature: float = 0.72) -> dict:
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
                return _extract_json_object(resp.json()["choices"][0]["message"]["content"])
            last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:140]}"
            print(f"[Brain] Groq fallback ({last_err})")
        except Exception as e:
            last_err = f"{model_name} error: {str(e)[:110]}"
    raise RuntimeError(f"All Groq text models failed. Last error: {last_err}")


def _find_banned_cliche(beats: list, title: str, hook: str) -> str:
    """فحص برمجي صارم يمنع أي عبارة ذكاء اصطناعي مبتذلة مذكورة في style_benchmark.json."""
    banned = config.BENCHMARK.get("banned_ai_cliches") or []
    full_text = " ".join([title, hook] + [str(b.get("spoken_line") or "") for b in beats]).lower()
    for phrase in banned:
        if phrase.lower() in full_text:
            return phrase
    return ""


def _choose_next_mode(history: list) -> str:
    """يبدّل تلقائياً بين الأنماط الثلاثة المعتمدة (مع تخطي اللقطة الواحدة عند غياب الرؤية الحقيقية)."""
    available = list(ROTATION_MODES)
    if not media.has_real_vision() and "active_single_dub" in available:
        available.remove("active_single_dub")
    if not history:
        return "mashup_pet_dubbing"
    last_mode = str(history[-1].get("mode") or "")
    if last_mode in available:
        return available[(available.index(last_mode) + 1) % len(available)]
    return available[0]


def _collect_seen_clip_ids(history: list) -> set:
    seen = set()
    for h in history[-80:]:
        if h.get("source_video_id"):
            seen.add(str(h["source_video_id"]))
        for cid in (h.get("used_clip_ids") or []):
            seen.add(str(cid))
    return seen


def _audit_script_gate1(draft: dict, mode: str, recent_titles: list) -> dict:
    beats = draft.get("beats") or []
    cliche = _find_banned_cliche(beats, str(draft.get("title") or ""), str(draft.get("hook_banner") or ""))
    if cliche:
        return {
            "approved": False,
            "brain_qa_score": 4,
            "critique": f"Contains banned AI cliché '{cliche}'. Rewrite in natural, punchy human speech.",
        }

    few_shot = config.BENCHMARK.get("few_shot_scripts", {}).get(mode, [])
    system_prompt = (
        "You are a ruthless US YouTube Shorts Comedy Editor auditing a script against our channel benchmark.\n"
        "REJECT immediately if the humor feels cheesy, robotic, poetic, documentary-like, or repetitive.\n"
        "APPROVE only if every sentence sounds like a real, witty human speaking fast on TikTok/Shorts, "
        "with an instant hook in Beat 1 and a genuinely clever ending.\n"
        "Return ONLY valid JSON."
    )
    user_prompt = (
        f"Mode: {mode}\n"
        f"Benchmark Reference Example:\n{json.dumps(few_shot, ensure_ascii=False)}\n"
        f"Recent titles to avoid repeating: {recent_titles}\n"
        f"DRAFT:\n{json.dumps(draft, ensure_ascii=False)}\n\n"
        "Return JSON:\n"
        "{\n"
        '  "approved": true or false,\n'
        '  "brain_qa_score": integer 1 to 10,\n'
        '  "title": "punchy US Shorts title under 52 chars",\n'
        '  "hook_banner": "3 to 6 punchy words max",\n'
        '  "description": "witty 1-sentence caption + #shorts #animals #funny #pets",\n'
        '  "pinned_comment": "fun question that sparks comments",\n'
        '  "critique": "1 short sentence verdict"\n'
        "}"
    )
    return _call_groq_json([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.25)


# ==============================================================================
# النمط 1: دبلجة اللقطات السريعة (Mashup — أسلوب الفيديوهات #2 و #3)
# ==============================================================================
def _build_mashup_pet_dubbing(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    pool = list(config.ACTIVE_ANIMAL_POOL)
    random.shuffle(pool)
    clip_count = random.choice([3, 4])

    print(f"[Mode: mashup_pet_dubbing] Fetching {clip_count} distinct active animal clips...")
    clips = media.find_verified_mashup_clips(pool, target_count=clip_count, seen_ids=seen_ids, work_dir=work_dir)

    clips_brief = [
        {"clip_number": i + 1, "animal": c["animal"], "visible_action": c["visible_action"]}
        for i, c in enumerate(clips)
    ]
    few_shot = config.BENCHMARK.get("few_shot_scripts", {}).get("mashup_pet_dubbing", [])
    banned_list = config.BENCHMARK.get("banned_ai_cliches", [])

    critique_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You write viral Dusty Dubs / OH My Funny Dog style fast animal voiceover mashups for US YouTube Shorts.\n"
            "You are given 3 or 4 REAL short animal clips with what is visibly happening in each.\n"
            "Write ONE super-punchy, casual, sarcastic first-person inner thought for EACH clip.\n\n"
            "STRICT BENCHMARK RULES:\n"
            f"1. Write EXACTLY {len(clips)} beats (one per clip, in exact order 1 to {len(clips)}).\n"
            "2. Each beat MUST be 11 to 17 words (fast 4-5 second delivery; total 48-68 words = 18-24 seconds).\n"
            "3. Sound like a real petty, dramatic human friend — casual contractions ('gonna', 'bro', 'listen', 'wait').\n"
            "4. Ground every joke ONLY in what is actually visible in that clip — NEVER invent flying/jumping if not shown.\n"
            f"5. NEVER use robotic AI phrases like: {', '.join(banned_list[:12])}.\n"
            "6. No stage directions (*laughs*), no emojis inside spoken_line. Final clip gets 'is_punchline': true.\n"
            "Return ONLY valid JSON."
        )
        user_prompt = (
            f"CHANNEL BENCHMARK EXAMPLE:\n{json.dumps(few_shot, ensure_ascii=False)}\n\n"
            f"REAL CLIPS TO DUB:\n{json.dumps(clips_brief, ensure_ascii=False)}\n"
            f"Recent titles to avoid: {recent_titles}\n"
            + (f"Fix previous critique: {critique_note}\n" if critique_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "title": "Viral US title under 52 chars",\n'
            '  "hook_banner": "3 to 6 punchy words",\n'
            '  "description": "Funny 1-sentence caption + #shorts #funnyanimals #pets #voiceover",\n'
            '  "pinned_comment": "Which clip was your favorite? 1, 2, or 3?",\n'
            '  "topic_fingerprint": "3_word_slug",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "beat_badge": "CLIP #1", "is_punchline": false}\n'
            "  ]\n"
            "}"
        )

        draft = _call_groq_json([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.78)
        beats = draft.get("beats") or []
        total_words = sum(len(str(b.get("spoken_line") or "").split()) for b in beats)
        if len(beats) != len(clips) or not (38 <= total_words <= 82):
            critique_note = f"Must have exactly {len(clips)} beats and 48-68 total words (got {len(beats)} beats, {total_words} words)."
            continue

        audit = _audit_script_gate1(draft, "mashup_pet_dubbing", recent_titles)
        score = int(audit.get("brain_qa_score") or 0)
        if audit.get("approved", False) and score >= config.MIN_BRAIN_QA_SCORE:
            print(f"[Gate 1] APPROVED Mashup Dub | Score={score}/10 | Clips={len(clips)} | Words={total_words}")
            desc = str(audit.get("description") or draft.get("description") or "").strip()
            if "#shorts" not in desc.lower():
                desc += " #shorts"
            used_ids = [c["pixabay_id"] for c in clips]
            return {
                "mode": "mashup_pet_dubbing",
                "animal": "_".join([c["animal"] for c in clips[:2]]),
                "title": str(audit.get("title") or draft.get("title")).strip()[:70],
                "hook_banner": " ".join(str(audit.get("hook_banner") or draft.get("hook_banner")).split()[:6]),
                "description": desc,
                "pinned_comment": str(audit.get("pinned_comment") or "Which animal won this one?").strip(),
                "topic_fingerprint": str(draft.get("topic_fingerprint") or "pet_mashup_dub").strip(),
                "beats": beats,
                "beat_clips": clips,
                "source_video_id": used_ids[0],
                "used_clip_ids": used_ids,
                "source_url": clips[0]["page_url"],
                "source_channel": "Pixabay Creators",
                "source_license": "Pixabay Content License (Royalty-Free)",
                "brain_qa_score": score,
                "brain_qa_notes": str(audit.get("critique", "Approved")),
            }

        critique_note = str(audit.get("critique") or "Make the jokes sharper and more casual.")
        print(f"[Gate 1] Rejected Mashup draft (score={score}/10): {critique_note}")

    raise RuntimeError("Gate 1 rejected all Mashup script drafts.")


# ==============================================================================
# النمط 2: الفضول وتفسير التصرّفات الغريبة (أسلوب الفيديو #5 — ليس قوائم جافة!)
# ==============================================================================
def _build_weird_behavior_hook(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    recent_fps = {str(h.get("topic_fingerprint") or "").lower() for h in history[-15:]}
    topics = list(config.WEIRD_BEHAVIOR_TOPICS)
    random.shuffle(topics)
    topic = topics[0]

    few_shot = config.BENCHMARK.get("few_shot_scripts", {}).get("weird_behavior_hook", [])
    banned_list = config.BENCHMARK.get("banned_ai_cliches", [])

    critique_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You write viral Whisker Wonders style pet-behavior curiosity YouTube Shorts.\n"
            "NO numbered listicles ('5 facts about...'). Tell ONE punchy, entertaining story explaining a weird real pet behavior.\n\n"
            "STRICT BENCHMARK RULES:\n"
            "1. Structure into EXACTLY 5 or 6 tight beats (total 55 to 75 words = 21-26 seconds spoken).\n"
            "2. Beat 1 MUST be an urgent curiosity/warning hook ('Never ignore your cat when...', 'Ever wonder why your dog...').\n"
            "3. Conversational, funny, relatable tone (mix real psychology with lighthearted pet humor).\n"
            "4. Final beat MUST be a direct relatable question for the comments ('Does your dog do this too?').\n"
            f"5. NEVER use banned AI phrases: {', '.join(banned_list[:12])}.\n"
            "6. For each beat provide 'pixabay_query' (1-2 simple concrete words like 'cat eyes', 'cat playing', 'dog couch') and 'fallback_query' (1 word like 'cat' or 'dog').\n"
            "Return ONLY valid JSON."
        )
        user_prompt = (
            f"CHANNEL BENCHMARK EXAMPLE:\n{json.dumps(few_shot, ensure_ascii=False)}\n\n"
            f"TOPIC: {topic}\n"
            f"Recent titles to avoid: {recent_titles}\n"
            f"Recent slugs to avoid: {list(recent_fps)}\n"
            + (f"Fix previous critique: {critique_note}\n" if critique_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "primary_animal": "cat or dog",\n'
            '  "title": "Curiosity US title under 52 chars",\n'
            '  "hook_banner": "3 to 6 punchy words",\n'
            '  "description": "Relatable 1-sentence caption + #shorts #catbehavior #pets #funny",\n'
            '  "pinned_comment": "Direct question to spark comments",\n'
            '  "topic_fingerprint": "3_word_slug",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "pixabay_query": "cat eyes", "fallback_query": "cat", "beat_badge": "", "is_punchline": false}\n'
            "  ]\n"
            "}"
        )

        draft = _call_groq_json([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.72)
        beats = draft.get("beats") or []
        total_words = sum(len(str(b.get("spoken_line") or "").split()) for b in beats)
        if not (5 <= len(beats) <= 6) or not (45 <= total_words <= 85):
            critique_note = f"Need 5-6 beats and 55-75 total words (got {len(beats)} beats, {total_words} words)."
            continue

        audit = _audit_script_gate1(draft, "weird_behavior_hook", recent_titles)
        score = int(audit.get("brain_qa_score") or 0)
        if audit.get("approved", False) and score >= config.MIN_BRAIN_QA_SCORE:
            print(f"[Gate 1] APPROVED Behavior Hook | Score={score}/10 | Beats={len(beats)} | Words={total_words}")
            beat_clips = media.find_verified_beat_clips(beats, seen_ids, work_dir)
            desc = str(audit.get("description") or draft.get("description") or "").strip()
            if "#shorts" not in desc.lower():
                desc += " #shorts"
            used_ids = [c["pixabay_id"] for c in beat_clips]
            return {
                "mode": "weird_behavior_hook",
                "animal": str(draft.get("primary_animal") or "pet").lower(),
                "title": str(audit.get("title") or draft.get("title")).strip()[:70],
                "hook_banner": " ".join(str(audit.get("hook_banner") or draft.get("hook_banner")).split()[:6]),
                "description": desc,
                "pinned_comment": str(audit.get("pinned_comment") or "Does your pet do this?").strip(),
                "topic_fingerprint": str(draft.get("topic_fingerprint") or "pet_behavior_hook").strip(),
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

        critique_note = str(audit.get("critique") or "Make the opening hook sharper and tone more natural.")
        print(f"[Gate 1] Rejected Behavior Hook draft (score={score}/10): {critique_note}")

    raise RuntimeError("Gate 1 rejected all Behavior Hook drafts.")


# ==============================================================================
# النمط 3: دبلجة اللقطة الواحدة النشطة (أسلوب الفيديو #1 — برؤية حقيقية فقط)
# ==============================================================================
def _build_active_single_dub(work_dir: str, history: list, seen_ids: set, recent_titles: list) -> dict:
    if not media.has_real_vision():
        raise RuntimeError("Real Vision required for active_single_dub (no blind dubbing allowed).")

    pool = list(config.ACTIVE_ANIMAL_POOL)
    random.shuffle(pool)
    primary_clip, vision_obs, chosen_animal = None, None, ""
    for entry in pool[:4]:
        print(f"[Mode: active_single_dub] Vision-inspecting active '{entry['animal']}' clips...")
        clip, obs = media.find_verified_single_pet_clip(entry["animal"], entry["queries"], seen_ids, work_dir)
        if clip and obs:
            primary_clip, vision_obs, chosen_animal = clip, obs, entry["animal"]
            break

    if not primary_clip or not vision_obs:
        raise RuntimeError("No high-action single clip passed Vision gate.")

    few_shot = config.BENCHMARK.get("few_shot_scripts", {}).get("active_single_dub", [])
    banned_list = config.BENCHMARK.get("banned_ai_cliches", [])

    critique_note = ""
    for attempt in range(1, 3):
        system_prompt = (
            "You write viral Dusty Dubs style single-clip pet inner monologues for US YouTube Shorts.\n"
            "You are given the EXACT visible progression across Frames 1 to 4.\n"
            "STRICT RULES:\n"
            "1. Write EXACTLY 4 snappy beats matching Frame 1 -> 2 -> 3 -> 4 strictly.\n"
            "2. Total words MUST be 48 to 68 words (18-24 seconds).\n"
            "3. Sound like a petty, overconfident human caught red-handed — zero documentary phrasing.\n"
            f"4. NEVER invent actions not in the frames, and NEVER use: {', '.join(banned_list[:12])}.\n"
            "Return ONLY valid JSON."
        )
        user_prompt = (
            f"BENCHMARK EXAMPLE:\n{json.dumps(few_shot, ensure_ascii=False)}\n\n"
            f"EXACT VISIBLE FRAMES:\n{json.dumps(vision_obs, ensure_ascii=False)}\n"
            + (f"Fix critique: {critique_note}\n" if critique_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "title": "Punchy US title under 52 chars",\n'
            '  "hook_banner": "3 to 6 punchy words",\n'
            '  "description": "Funny 1-sentence caption + #shorts #funnyanimals #pets #comedy",\n'
            '  "pinned_comment": "Relatable pet question",\n'
            '  "topic_fingerprint": "3_word_slug",\n'
            '  "beats": [\n'
            '    {"spoken_line": "...", "is_punchline": false},\n'
            '    {"spoken_line": "...", "is_punchline": false},\n'
            '    {"spoken_line": "...", "is_punchline": false},\n'
            '    {"spoken_line": "...", "is_punchline": true}\n'
            "  ]\n"
            "}"
        )

        draft = _call_groq_json([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0.75)
        beats = draft.get("beats") or []
        total_words = sum(len(str(b.get("spoken_line") or "").split()) for b in beats)
        if len(beats) != 4 or not (40 <= total_words <= 78):
            critique_note = f"Need 4 beats and 48-68 words (got {len(beats)} beats, {total_words} words)."
            continue

        audit = _audit_script_gate1(draft, "active_single_dub", recent_titles)
        score = int(audit.get("brain_qa_score") or 0)
        if audit.get("approved", False) and score >= config.MIN_BRAIN_QA_SCORE:
            print(f"[Gate 1] APPROVED Active Single Dub | Score={score}/10 | Words={total_words}")
            desc = str(audit.get("description") or draft.get("description") or "").strip()
            if "#shorts" not in desc.lower():
                desc += " #shorts"
            return {
                "mode": "active_single_dub",
                "animal": chosen_animal,
                "title": str(audit.get("title") or draft.get("title")).strip()[:70],
                "hook_banner": " ".join(str(audit.get("hook_banner") or draft.get("hook_banner")).split()[:6]),
                "description": desc,
                "pinned_comment": str(audit.get("pinned_comment") or "Would your pet do this?").strip(),
                "topic_fingerprint": str(draft.get("topic_fingerprint") or f"single_{chosen_animal}").strip(),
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

        critique_note = str(audit.get("critique") or "Make the voiceover snappier and funnier.")

    raise RuntimeError("Gate 1 rejected all Active Single Dub drafts.")


def create_audited_episode(work_dir: str) -> dict:
    history = load_history()
    seen_ids = _collect_seen_clip_ids(history)
    recent_titles = [h.get("title", "") for h in history[-12:] if h.get("title")]

    primary_mode = _choose_next_mode(history)
    builders = {
        "mashup_pet_dubbing": _build_mashup_pet_dubbing,
        "weird_behavior_hook": _build_weird_behavior_hook,
        "active_single_dub": _build_active_single_dub,
    }
    order = [primary_mode] + [m for m in ("mashup_pet_dubbing", "weird_behavior_hook") if m != primary_mode]

    last_err = ""
    for mode_name in order:
        try:
            print(f"[Brain] Starting production mode: {mode_name}")
            return builders[mode_name](work_dir, history, seen_ids, recent_titles)
        except Exception as e:
            last_err = str(e)
            print(f"[Brain] Mode '{mode_name}' skipped ({last_err}); trying next mode...")

    raise RuntimeError(f"All production modes failed. Last error: {last_err}")
