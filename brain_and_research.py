import datetime
import json
import os
import random
import re
import subprocess
import requests
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# سيناريوهات يومية عالمية مضحكة ومجربة في YouTube Shorts مع خلفيات أماكن حقيقية نظيفة (بلا حيوانات دخيلة)
RELATABLE_SCENARIOS = [
    {
        "scenario_id": "mom_dishes_chore",
        "theme": "Mom asks you to do one tiny chore right when you finally sit down to relax",
        "char_a": "ME",
        "char_b": "MOM",
        "bg_queries": ["modern home kitchen interior", "living room couch cozy", "kitchen sink counter"],
    },
    {
        "scenario_id": "boss_friday_5pm",
        "theme": "Boss drops a 'quick urgent task' at 4:58 PM on Friday right as you pack your bag",
        "char_a": "ME",
        "char_b": "BOSS",
        "bg_queries": ["modern office workspace desk", "corporate office interior", "office computer monitor"],
    },
    {
        "scenario_id": "job_interview_salary",
        "theme": "Job interview where HR asks why you want the job and you try not to say 'because I like eating food and paying rent'",
        "char_a": "ME",
        "char_b": "HR",
        "bg_queries": ["office meeting room interior", "corporate conference table", "modern office desk"],
    },
    {
        "scenario_id": "exam_night_before",
        "theme": "Trying to study the entire semester at 2 AM the night before the exam while your brain sabotages you",
        "char_a": "ME",
        "char_b": "MY BRAIN",
        "bg_queries": ["study desk night lamp", "university library books", "bedroom desk laptop"],
    },
    {
        "scenario_id": "teacher_random_question",
        "theme": "Making accidental eye contact with the teacher when nobody knows the answer in class",
        "char_a": "ME",
        "char_b": "TEACHER",
        "bg_queries": ["school classroom empty desks", "university lecture hall", "classroom chalkboard"],
    },
    {
        "scenario_id": "alarm_monday_morning",
        "theme": "You vs your 6:00 AM Monday alarm clock negotiating for 'just five more minutes'",
        "char_a": "ME",
        "char_b": "ALARM",
        "bg_queries": ["cozy bedroom morning light", "bedroom bed window sunlight", "home bedroom interior"],
    },
    {
        "scenario_id": "payday_vs_bills",
        "theme": "Feeling like a billionaire for 10 seconds on payday until Rent and Bills walk into the room",
        "char_a": "ME",
        "char_b": "BILLS",
        "bg_queries": ["shopping mall interior", "city street cafe", "modern apartment living room"],
    },
    {
        "scenario_id": "gym_day_one",
        "theme": "Walking into the gym on Day 1 thinking you are an athlete vs your body after 3 minutes on the treadmill",
        "char_a": "ME",
        "char_b": "MY LEGS",
        "bg_queries": ["fitness gym interior", "gym weights equipment", "modern gym floor"],
    },
    {
        "scenario_id": "friend_borrowing_food",
        "theme": "Your friend says 'I'm not hungry, I don't want anything' then eats half your fries",
        "char_a": "ME",
        "char_b": "FRIEND",
        "bg_queries": ["fast food restaurant table", "coffee shop interior table", "cafe restaurant cozy"],
    },
    {
        "scenario_id": "diet_at_midnight",
        "theme": "Eating healthy salads all day vs your 2 AM self standing in front of the open fridge",
        "char_a": "ME AT 2AM",
        "char_b": "MY DIET",
        "bg_queries": ["home kitchen night", "modern kitchen interior", "kitchen dining table"],
    },
    {
        "scenario_id": "mom_guest_coming",
        "theme": "Mom announces guests are arriving in 10 minutes and suddenly the whole house must look like a museum",
        "char_a": "ME",
        "char_b": "MOM",
        "bg_queries": ["living room sofa home", "clean modern apartment", "home hallway interior"],
    },
    {
        "scenario_id": "group_project_lazy",
        "theme": "Doing 99% of the group project while the lazy teammate shows up on presentation day acting proud",
        "char_a": "ME",
        "char_b": "TEAMMATE",
        "bg_queries": ["university library study", "office desk laptop", "classroom presentation"],
    },
]

# حظر كلمات الحيوانات في استعلامات الخلفية حتى لا تجلب Pixabay نموراً أو قططاً عشوائية في الخلفية
BANNED_BG_WORDS = (
    "cat", "kitten", "dog", "puppy", "tiger", "leopard", "lion", "animal",
    "pet", "wildlife", "forest beast", "cartoon", "anime", "meme",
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
        "scenario_id": episode.get("scenario_id", ""),
        "pov_banner": episode.get("pov_banner", ""),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-60:], f, indent=2, ensure_ascii=False)


def get_us_season_context() -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    month = now.month
    weekday = now.strftime("%A")
    if month in (11, 12):
        season = "US holiday & winter season (cold mornings, Black Friday/Christmas spending, family visits, finals)."
    elif month in (1, 2):
        season = "US winter & New Year season (broken gym resolutions, freezing mornings, back to work/school)."
    elif month in (3, 4, 5):
        season = "US Spring season (spring exams, sunny weather while stuck at work/school)."
    elif month in (6, 7, 8):
        season = "US Summer season (heatwaves, AC bills, summer laziness, iced coffee)."
    else:
        season = "US Fall season (back to school/office routine, cozy blankets, rainy days)."
    return f"Today is {weekday}, {now.strftime('%B %d, %Y')}. Seasonal US context: {season}"


def fetch_live_catmeme_trends() -> list:
    """رادار خفيف يلتقط أنماط عناوين POV Cat Memes الرائجة حالياً على YouTube Shorts."""
    titles = []
    try:
        res = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--dump-json", "--no-warnings", "ytsearch5:CAT MEMES POV relatable shorts"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    t = str(item.get("title", "")).strip()
                    if t:
                        titles.append(t[:85])
                except Exception:
                    continue
    except Exception as e:
        print(f"[Brain] Live trend radar skipped safely: {e}")
    return titles[:5]


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object found in Groq response.")
    return json.loads(txt[s:e + 1])


def _call_groq_json(messages: list, temperature: float = 0.85) -> dict:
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
            resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=45)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_json_object(content)
            last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:160]}"
            print(f"[Brain] Model fallback ({last_err})")
        except Exception as e:
            last_err = f"{model_name} error: {str(e)[:140]}"
            print(f"[Brain] Model note ({last_err})")

    raise RuntimeError(f"All Groq text models failed. Last error: {last_err}")


def _pick_fresh_scenario(history: list) -> dict:
    recent_ids = {h.get("scenario_id") for h in history[-6:]}
    pool = [s for s in RELATABLE_SCENARIOS if s["scenario_id"] not in recent_ids] or RELATABLE_SCENARIOS
    return random.choice(pool)


def _director_write_skit(scenario: dict, season_ctx: str, trends: list, recent_titles: list) -> dict:
    """الطبقة الأولى من العقل: كاتب سكيتشات POV Cat Memes حقيقية بإيقاع سريع ومضحك."""
    emotions_str = ", ".join(config.VALID_EMOTIONS)
    system_prompt = (
        "You are an elite viral YouTube Shorts comedy writer specializing in 'POV Cat Memes' (like Cat Memes Hub / OhCrayZ).\n"
        "HOW THIS VIDEO FORMAT WORKS:\n"
        "- There is NO boring AI narrator! Instead, animated green-screen Cat Memes act out a hilarious relatable human skit "
        "over a real-world background (office, kitchen, bedroom, classroom, gym), using the cats' REAL iconic meme sounds "
        "(meowing, screaming, 'Huh?', crying, happy happy cat, yapping) + bold on-screen dialogue captions + role labels.\n"
        "- A bold 'POV: ...' banner stays at the top so viewers instantly get the joke in 0.5 seconds.\n\n"
        "STRICT COMEDY RULES:\n"
        "1. Structure a tight 5-beat or 6-beat comedy arc (total duration 18 to 26 seconds): "
        "Beat 1 = Setup/Calm -> Beat 2 = Disruption -> Beat 3 = Ridiculous Excuse/Reaction -> Beat 4 = Escalation -> Beat 5/6 = Killer Punchline Twist.\n"
        "2. Keep EVERY dialogue line ULTRA-SHORT and punchy (3 to 11 words max) so it is effortlessly readable in 2.5-4.0 seconds.\n"
        "3. Use ONLY these exact emotion keys for cats: "
        f"[{emotions_str}]. Match the meme emotion perfectly to the joke (e.g., 'shocked' for 'Huh?!', 'crying'/'sad' for defeat, 'angry' for yelling, 'side_eye' for suspicion, 'happy'/'dancing' for celebration, 'talking' for excuses).\n"
        "4. Use at least 4 DIFFERENT emotions across the skit so the video feels dynamic and fresh.\n"
        "5. Keep content 100% advertiser-friendly (no slurs, no harm to kids, pure relatable everyday US comedy).\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Write a laugh-out-loud POV Cat Meme Short:\n"
        f"- Scenario Theme: {scenario['theme']}\n"
        f"- Character A (Left): {scenario['char_a']}\n"
        f"- Character B (Right): {scenario['char_b']}\n"
        f"- Context: {season_ctx}\n"
        f"- Viral Reference Styles (do not copy): {trends}\n"
        f"- Recent titles to avoid: {recent_titles}\n\n"
        "Return JSON with EXACT schema:\n"
        "{\n"
        '  "title": "Punchy viral Shorts title under 58 chars, e.g. CAT MEMES: When Boss Emails At 4:59 PM",\n'
        '  "pov_banner": "Short scroll-stopping top text (6 to 11 words max), starting with POV: or When...",\n'
        '  "description": "Funny 1-sentence caption + #shorts #catmemes #relatable #funny",\n'
        '  "pinned_comment": "Funny relatable question to spark comments",\n'
        '  "topic_fingerprint": "3_word_unique_slug",\n'
        '  "char_a_label": "SHORT UPPERCASE ROLE (e.g. ME)",\n'
        '  "char_b_label": "SHORT UPPERCASE ROLE (e.g. BOSS)",\n'
        '  "beats": [\n'
        "    {\n"
        '      "speaker": "A" | "B" | "BOTH",\n'
        '      "emotion_a": "valid_emotion_key",\n'
        '      "emotion_b": "valid_emotion_key or none",\n'
        '      "line": "Ultra-short funny dialogue or action caption (3-11 words)",\n'
        '      "duration_sec": 3.0,\n'
        '      "camera_fx": "none" | "punch_zoom" | "shake",\n'
        '      "sfx": "none" | "pop" | "vine_boom" | "record_scratch"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.88,
    )


def _auditor_upgrade_skit(draft: dict, scenario: dict) -> dict:
    """الطبقة الثانية من العقل (Joke-Engineering Auditor): يرفع حدة النكتة والتوقيت قبل المونتاج."""
    emotions_str = ", ".join(config.VALID_EMOTIONS)
    auditor_system = (
        "You are a ruthless Viral Comedy Editor & Joke-Engineering Auditor for YouTube Shorts.\n"
        "Audit and UPGRADE this POV Cat Memes skit JSON before rendering:\n"
        "1. PUNCHINESS: Rewrite any generic, robotic, or unfunny line into sharp, relatable Gen-Z / US internet humor.\n"
        "2. READABILITY: Every 'line' MUST be 2 to 11 words max (no long sentences!). 'pov_banner' MUST be under 11 words and hook instantly.\n"
        "3. COMEDIC TIMING: Keep 5 or 6 beats. Each beat 'duration_sec' MUST be between 2.4 and 4.4 seconds (total ~17-25s for max loop rate).\n"
        "4. VISUAL VARIETY: Ensure 'emotion_a' and 'emotion_b' strictly use valid keys "
        f"[{emotions_str}] (or 'none' for emotion_b only on beat 1 if character B hasn't entered yet). "
        "Do NOT repeat the exact same active emotion in back-to-back beats.\n"
        "5. FX DISCIPLINE: Use 'shake' only on angry/shocked moments and 'punch_zoom' on the twist/punchline beat.\n"
        "Return the COMPLETE upgraded JSON object plus:\n"
        '  "brain_qa_score": integer 1 to 10 (after your upgrades),\n'
        '  "brain_qa_notes": "brief 1-sentence comedy verdict".'
    )

    auditor_user = (
        f"Scenario theme: {scenario['theme']}\n"
        f"Draft JSON to audit & upgrade:\n{json.dumps(draft, ensure_ascii=False)}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": auditor_system},
            {"role": "user", "content": auditor_user},
        ],
        temperature=0.4,
    )


def _clean_emotion(val: str, allow_none: bool = False) -> str:
    e = re.sub(r"[^a-z_]", "", str(val or "").strip().lower())
    if allow_none and e in ("", "none", "null"):
        return "none"
    if e in config.CAT_MEME_CATALOG:
        return e
    # مطابقة تقريبية ذكية إذا اخترع النموذج مرادفاً
    alias_map = {
        "mad": "angry", "furious": "angry", "yelling": "angry", "screaming": "angry",
        "surprised": "shocked", "confused": "shocked", "huh": "shocked", "stunned": "shocked",
        "suspicious": "side_eye", "judging": "side_eye", "staring": "side_eye",
        "excited": "happy", "joy": "happy", "smiling": "happy", "celebrating": "dancing",
        "working": "typing", "studying": "typing", "coding": "typing",
        "sleepy": "tired", "exhausted": "tired", "bored": "tired", "dead": "tired",
        "hungry": "eating", "snack": "eating", "munching": "eating",
        "yapping": "talking", "arguing": "talking", "explaining": "talking",
        "sobbing": "crying", "weeping": "crying", "devastated": "sad",
        "mocking": "laughing", "giggling": "laughing", "funny": "laughing",
    }
    for k, target in alias_map.items():
        if k in e:
            return target
    return "shocked" if not allow_none else "none"


def _sanitize_bg_queries(queries: list) -> list:
    clean = []
    for q in queries:
        low = re.sub(r"[^a-zA-Z0-9\s]", " ", str(q or "").lower())
        low = re.sub(r"\s+", " ", low).strip()
        if not low:
            continue
        if any(bad in low for bad in BANNED_BG_WORDS):
            continue
        if low not in clean:
            clean.append(low)
    if not clean:
        clean = ["modern apartment interior", "office room interior", "cozy living room"]
    return clean[:4]


def _normalize_and_validate(ep: dict, scenario: dict) -> tuple:
    if not isinstance(ep, dict):
        return False, "Episode response is not a JSON object."

    raw_beats = ep.get("beats")
    if not isinstance(raw_beats, list) or not (4 <= len(raw_beats) <= 7):
        return False, f"Invalid beats count: {len(raw_beats) if isinstance(raw_beats, list) else 'none'}."

    char_a_label = re.sub(r"[^A-Za-z0-9\s\-]", "", str(ep.get("char_a_label") or scenario["char_a"])).strip().upper()[:14] or "ME"
    char_b_label = re.sub(r"[^A-Za-z0-9\s\-]", "", str(ep.get("char_b_label") or scenario["char_b"])).strip().upper()[:14] or "BOSS"

    norm_beats = []
    used_emotions = set()
    total_dur = 0.0

    for idx, b in enumerate(raw_beats):
        if not isinstance(b, dict):
            return False, f"Beat #{idx} is malformed."

        speaker = str(b.get("speaker", "A")).strip().upper()
        if speaker not in ("A", "B", "BOTH"):
            speaker = "A" if idx % 2 == 0 else "B"

        emo_a = _clean_emotion(b.get("emotion_a"), allow_none=False)
        emo_b = _clean_emotion(b.get("emotion_b"), allow_none=True)
        if speaker in ("B", "BOTH") and emo_b == "none":
            emo_b = _clean_emotion("talking" if idx % 2 == 0 else "angry", allow_none=False)

        used_emotions.add(emo_a)
        if emo_b != "none":
            used_emotions.add(emo_b)

        line = re.sub(r"\s+", " ", str(b.get("line", "")).strip())
        line = re.sub(r"[\[\]]", "", line).strip()
        words = line.split()
        if len(words) < 2:
            return False, f"Beat #{idx} dialogue line too short."
        if len(words) > 13:
            line = " ".join(words[:12]) + "..."

        try:
            dur = float(b.get("duration_sec", 3.2))
        except Exception:
            dur = 3.2
        dur = max(2.4, min(4.6, round(dur, 2)))
        total_dur += dur

        cam_fx = str(b.get("camera_fx", "none")).strip().lower()
        if cam_fx not in ("none", "punch_zoom", "shake"):
            cam_fx = "none"
        if idx == len(raw_beats) - 1 and cam_fx == "none":
            cam_fx = "punch_zoom"

        sfx = str(b.get("sfx", "none")).strip().lower()
        if sfx not in ("none", "pop", "vine_boom", "record_scratch"):
            sfx = "none"

        norm_beats.append({
            "speaker": speaker,
            "role_label": char_a_label if speaker == "A" else (char_b_label if speaker == "B" else f"{char_a_label} & {char_b_label}"),
            "emotion_a": emo_a,
            "emotion_b": emo_b,
            "active_emotion": emo_b if speaker == "B" else emo_a,
            "line": line,
            "duration_sec": dur,
            "camera_fx": cam_fx,
            "sfx": sfx,
        })

    if len(used_emotions) < 3:
        return False, f"Too little visual emotion variety ({len(used_emotions)} emotions)."

    if not (config.MIN_DURATION <= total_dur <= config.MAX_DURATION):
        # ضبط متناسب لطول المشاهد لتبقى ضمن النطاق المثالي (17-28 ثانية)
        scale = 22.0 / max(1.0, total_dur)
        for nb in norm_beats:
            nb["duration_sec"] = round(max(2.3, min(4.6, nb["duration_sec"] * scale)), 2)

    qa_score = int(ep.get("brain_qa_score") or 8)
    if qa_score < config.MIN_BRAIN_QA_SCORE:
        return False, f"Joke Auditor rejected skit (score={qa_score} < {config.MIN_BRAIN_QA_SCORE})."

    pov_banner = re.sub(r"\s+", " ", str(ep.get("pov_banner") or f"POV: {scenario['theme']}").strip())
    pov_banner = " ".join(pov_banner.split()[:12])
    title = str(ep.get("title") or f"CAT MEMES: {pov_banner}").strip()[:72]
    desc = str(ep.get("description") or f"{pov_banner} #shorts #catmemes #relatable #funny").strip()
    if "#shorts" not in desc.lower():
        desc = f"{desc} #shorts"
    pinned = str(ep.get("pinned_comment") or "Be honest, has this happened to you this week?").strip()
    fp = str(ep.get("topic_fingerprint") or scenario["scenario_id"]).strip()

    clean_episode = {
        "title": title,
        "pov_banner": pov_banner,
        "description": desc,
        "pinned_comment": pinned,
        "topic_fingerprint": fp,
        "scenario_id": scenario["scenario_id"],
        "char_a_label": char_a_label,
        "char_b_label": char_b_label,
        "background_queries": _sanitize_bg_queries(scenario["bg_queries"]),
        "beats": norm_beats,
        "emotions_used": sorted(list(used_emotions)),
        "brain_qa_score": qa_score,
        "brain_qa_notes": str(ep.get("brain_qa_notes", "Passed comedy audit.")),
    }
    return True, clean_episode


def generate_episode() -> dict:
    """يشغّل العقل المزدوج (كاتب POV Cat Memes + مدقق هندسة النكتة) حتى إخراج حلقة مضحكة معتمدة."""
    history = load_history()
    recent_titles = [h.get("title", "") for h in history[-10:] if h.get("title")]
    season_ctx = get_us_season_context()
    trends = fetch_live_catmeme_trends()

    last_err = "Unknown generation failure."
    for attempt in range(1, 4):
        scenario = _pick_fresh_scenario(history)
        print(
            f"[Brain] Attempt {attempt}/3 | Scenario={scenario['scenario_id']} | "
            f"Cast={scenario['char_a']} vs {scenario['char_b']}"
        )
        try:
            draft = _director_write_skit(scenario, season_ctx, trends, recent_titles)
            audited = _auditor_upgrade_skit(draft, scenario)
            ok, result = _normalize_and_validate(audited, scenario)
            if ok:
                print(
                    f"[Joke Auditor] APPROVED | Score={result['brain_qa_score']}/10 | "
                    f"Beats={len(result['beats'])} | Emotions={result['emotions_used']} | "
                    f"POV='{result['pov_banner']}' | Notes: {result['brain_qa_notes']}"
                )
                return result
            last_err = str(result)
            print(f"[Joke Auditor] Rejected attempt {attempt}: {last_err}")
        except Exception as e:
            last_err = str(e)
            print(f"[Brain] Attempt {attempt} error: {last_err}")

    raise RuntimeError(f"POV Cat Memes Brain failed after 3 attempts: {last_err}")
