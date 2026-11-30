import datetime
import json
import os
import random
import re
import subprocess
import requests
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# ملفات تعريف الأبطال المتوافقة 100% مع مكتبة Pixabay الحقيقية
STAR_PROFILES = [
    {
        "character_id": "barnaby_orange_cat",
        "star_animal": "orange cat",
        "species_tag": "cat",
        "persona": "entitled dramatic orange tabby cat who thinks he owns the house and pays zero rent",
        "voice_id": "en-US-AndrewMultilingualNeural",
        "voice_rate": "+8%",
        "fallback_queries": [
            "orange cat staring",
            "funny cat face",
            "cat looking angry",
            "ginger cat home",
            "cat eyes close up",
            "cat grooming",
        ],
    },
    {
        "character_id": "shadow_black_cat",
        "star_animal": "black cat",
        "species_tag": "cat",
        "persona": "sarcastic judgmental black cat who secretly runs the house like a strict CEO",
        "voice_id": "en-US-BrianMultilingualNeural",
        "voice_rate": "+7%",
        "fallback_queries": [
            "black cat staring",
            "black cat eyes",
            "cat staring camera",
            "cat indoors",
            "cat yawning",
            "cat sitting sofa",
        ],
    },
    {
        "character_id": "luna_tabby_cat",
        "star_animal": "tabby cat",
        "species_tag": "cat",
        "persona": "passive-aggressive indoor house cat who rates her human servant 1 star daily",
        "voice_id": "en-US-AvaMultilingualNeural",
        "voice_rate": "+8%",
        "fallback_queries": [
            "cat staring camera",
            "tabby cat face",
            "cat eating food",
            "cat playing home",
            "cute cat looking",
            "cat sleeping bed",
        ],
    },
    {
        "character_id": "cooper_golden",
        "star_animal": "golden retriever dog",
        "species_tag": "dog",
        "persona": "overdramatic golden retriever who acts innocent after destroying pillows or stealing snacks",
        "voice_id": "en-US-AndrewMultilingualNeural",
        "voice_rate": "+9%",
        "fallback_queries": [
            "golden retriever face",
            "funny dog staring",
            "happy golden retriever",
            "dog begging food",
            "dog lying sofa",
            "dog head tilt",
        ],
    },
    {
        "character_id": "zeus_husky",
        "star_animal": "husky dog",
        "species_tag": "dog",
        "persona": "loud opinionated husky who complains dramatically about minor inconveniences",
        "voice_id": "en-US-ChristopherNeural",
        "voice_rate": "+9%",
        "fallback_queries": [
            "husky dog face",
            "husky staring",
            "funny dog barking",
            "dog looking camera",
            "husky indoors",
            "dog playing",
        ],
    },
    {
        "character_id": "biscuit_pug",
        "star_animal": "pug dog",
        "species_tag": "dog",
        "persona": "grumpy food-obsessed pug who judges everyone while breathing heavily",
        "voice_id": "en-US-EmmaMultilingualNeural",
        "voice_rate": "+7%",
        "fallback_queries": [
            "pug dog face",
            "funny pug staring",
            "dog eating snack",
            "small dog sofa",
            "cute dog eyes",
            "dog sleeping",
        ],
    },
]

# قوالب كوميدية مبنية حصراً على سلوكيات حقيقية متوفرة بكثرة في Pixabay
COMEDY_ANGLES = [
    {
        "format_type": "empty_bowl_betrayal",
        "premise": "The bottom 2% of the food bowl is visible, so the pet accuses the human of starvation and files a mental HR complaint.",
        "music_mood": "playful_sneaky",
    },
    {
        "format_type": "3am_zoomies_defense",
        "premise": "Defending why sprinting across the house at 3 AM and waking up the human is actually a vital security service.",
        "music_mood": "goofy_upbeat",
    },
    {
        "format_type": "work_from_home_boss",
        "premise": "Judging the human for staring at a glowing laptop all day instead of handing out snacks and belly rubs.",
        "music_mood": "playful_sneaky",
    },
    {
        "format_type": "guilty_crime_alibi",
        "premise": "Caught red-handed after messing up the living room or stealing food, insisting with zero shame that the furniture exploded by itself.",
        "music_mood": "dramatic_comedy",
    },
    {
        "format_type": "expensive_bed_rejection",
        "premise": "Explaining why the $90 luxury pet bed is garbage compared to an empty cardboard box or the middle of the human's pillow.",
        "music_mood": "goofy_upbeat",
    },
    {
        "format_type": "vet_trip_betrayal",
        "premise": "Exposing the human's biggest lie: promising a fun car ride and pulling into the vet parking lot.",
        "music_mood": "dramatic_comedy",
    },
    {
        "format_type": "closed_door_crisis",
        "premise": "The audacity of the human closing the bathroom or bedroom door for five seconds, treated like an international emergency.",
        "music_mood": "playful_sneaky",
    },
    {
        "format_type": "human_food_tax",
        "premise": "Explaining the mandatory Cheese & Snack Tax whenever the human opens the fridge or eats dinner on the couch.",
        "music_mood": "goofy_upbeat",
    },
]

# كلمات خيالية محظورة في استعلامات البحث لأنها غير موجودة في فيديوهات Pixabay الحقيقية
BANNED_QUERY_TERMS = (
    "courtroom", "judge", "gavel", "lawyer", "lawsuit", "prison", "mugshot",
    "iphone", "smartphone", "typing", "suit", "necktie", "briefcase",
    "driving", "steering wheel", "cooking", "chef", "police officer",
    "bank", "cashier", "restaurant waiter", "superhero", "spaceship", "alien",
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
        "format_type": episode.get("format_type", ""),
        "character_id": episode.get("character_id", ""),
        "species_tag": episode.get("species_tag", ""),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-60:], f, indent=2, ensure_ascii=False)


def get_us_season_context() -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    month = now.month
    day = now.day
    weekday = now.strftime("%A")

    if month == 11 and day >= 20:
        season = "Late November / Thanksgiving & Black Friday week in the US (leftover turkey, online delivery boxes, cold weather)."
    elif month == 12:
        season = "December holiday season in the US (Christmas trees to knock over, cold winter blankets, delivery boxes)."
    elif month == 1:
        season = "January winter & New Year resolutions in the US (humans trying diets, freezing walks, staying under blankets)."
    elif month == 2:
        season = "February winter & Valentine's vibes in the US (cold mornings, cozy couch naps)."
    elif month in (3, 4, 5):
        season = "US Spring season (shedding fur everywhere, allergies, open windows, sunny naps)."
    elif month in (6, 7, 8):
        season = "US Summer season (hogging the air conditioner, ice cubes, lazy afternoons)."
    elif month == 10:
        season = "US October & Halloween season (spooky shadows at 3 AM, pumpkin spice chaos, crisp fall air)."
    else:
        season = "US Autumn cozy season (sweater weather, back-to-routine workdays, warm blankets)."

    return f"Today is {weekday}, {now.strftime('%B %d, %Y')}. Seasonal US vibe: {season}"


def fetch_live_pet_trends() -> list:
    """رادار خفيف يلتقط أنماط العناوين الرائجة في كوميديا الحيوانات الأمريكية على YouTube Shorts."""
    queries = [
        "ytsearch5:funny cat voiceover shorts",
        "ytsearch5:funny dog voiceover shorts",
    ]
    q = random.choice(queries)
    titles = []
    try:
        res = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--dump-json", "--no-warnings", q],
            capture_output=True,
            text=True,
            timeout=16,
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
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in LLM response.")
    return json.loads(txt[start:end + 1])


def _call_groq_json(messages: list, temperature: float = 0.8) -> dict:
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
            last_err = f"{model_name} HTTP {resp.status_code}: {resp.text[:180]}"
            print(f"[Brain] Groq model fallback ({last_err})")
        except Exception as e:
            last_err = f"{model_name} error: {str(e)[:160]}"
            print(f"[Brain] Groq call note ({last_err})")

    raise RuntimeError(f"All Groq text models failed. Last error: {last_err}")


def _pick_fresh_combo(history: list) -> tuple:
    recent_chars = {h.get("character_id") for h in history[-3:]}
    recent_formats = {h.get("format_type") for h in history[-5:]}

    char_pool = [c for c in STAR_PROFILES if c["character_id"] not in recent_chars] or STAR_PROFILES
    fmt_pool = [f for f in COMEDY_ANGLES if f["format_type"] not in recent_formats] or COMEDY_ANGLES

    return random.choice(char_pool), random.choice(fmt_pool)


def _director_generate_draft(star: dict, angle: dict, season_ctx: str, trends: list, recent_titles: list) -> dict:
    """الطبقة الأولى من العقل: كتابة سيناريو كوميدي أمريكي بضمير المتكلم متوافق مع الفيديو الحقيقي."""
    system_prompt = (
        "You are an elite viral US YouTube Shorts comedy writer and video director for '@CorporatePawsUs'.\n"
        "CRITICAL SYSTEM ARCHITECTURE RULE:\n"
        "Every single visual shot is fetched from REAL stock video clips on Pixabay (NO AI images, NO cartoons, NO fantasy).\n"
        "Therefore:\n"
        "1. Write ONLY hilarious FIRST-PERSON sarcastic monologues spoken BY the pet ('I', 'my human', 'bro', 'excuse me'). "
        "NEVER write dry documentary or news-report narration like 'The prosecution argues' or 'Today we look at'.\n"
        "2. Base every joke on REAL pet behaviors that exist in real home videos: staring angrily, yawning, eating, "
        "sleeping on the couch/bed, looking guilty, begging for food, playing, hiding under blankets, tilting head, grooming.\n"
        "3. NEVER ask for impossible stock video clips (NO courtrooms, NO judges, NO phones, NO driving, NO wearing suits).\n"
        "4. Keep total spoken words STRICTLY between 55 and 85 words (so the final Short is a punchy 24-36 seconds).\n"
        "5. Structure: 5 or 6 spoken narration beats. Each beat has exactly 2 visual shots (10 to 12 total shots).\n"
        "   - Beat 1 MUST be a brutal scroll-stopping 1-sentence hook (pace='hook').\n"
        "   - Middle beats escalate the petty drama with sharp American humor (pace='normal').\n"
        "   - Final beat delivers a killer punchline + quick comment-bait question (pace='punchline').\n"
        "6. Every shot MUST include 'search_queries': a list of 3 ultra-simple 2-to-3 word English stock video queries "
        "STRICTLY featuring the SAME animal species (never switch species or ask for unrelated people).\n"
        "Return ONLY valid JSON."
    )

    user_prompt = (
        f"Create a fresh, laugh-out-loud YouTube Short episode.\n"
        f"- Star Animal: {star['star_animal']} (species_tag MUST stay '{star['species_tag']}')\n"
        f"- Persona: {star['persona']}\n"
        f"- Comedy Premise ({angle['format_type']}): {angle['premise']}\n"
        f"- Context: {season_ctx}\n"
        f"- Current Viral Title Styles for inspiration (do not copy): {trends}\n"
        f"- Recent channel titles to avoid repeating: {recent_titles}\n\n"
        "Return JSON with EXACT schema:\n"
        "{\n"
        '  "title": "Punchy viral US Shorts title under 55 chars with 1 emoji",\n'
        '  "hook_overlay": "2 to 5 bold words shown on screen for first 3 seconds (e.g. POV: 3 AM Zoomies)",\n'
        '  "description": "Short funny caption + 3-4 targeted hashtags including #shorts #funnyanimals",\n'
        '  "pinned_comment": "Short funny debate question to trigger US comments",\n'
        '  "topic_fingerprint": "3_word_unique_slug",\n'
        '  "narration_beats": [\n'
        "    {\n"
        '      "text": "Short punchy spoken line in first-person US English.",\n'
        '      "pace": "hook" | "normal" | "punchline",\n'
        '      "sfx": "pop" | "whoosh" | "boing" | "none",\n'
        '      "shots": [\n'
        "        {\n"
        '          "search_queries": ["2-3 word real query 1", "2-3 word query 2", "broad animal query 3"],\n'
        '          "visual_expectation": "Brief description of what real animal clip should show",\n'
        '          "snap_zoom": true or false\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.85,
    )


def _auditor_review_and_fix(draft: dict, star: dict) -> dict:
    """الطبقة الثانية من العقل: مدقق ذكي يراجع السيناريو ويصلح أي خلل قبل تحميل الفيديوهات."""
    auditor_system = (
        "You are a ruthless YouTube Shorts Quality Controller & System Architect.\n"
        "Your job is to inspect a generated episode JSON and FIX any flaw that could ruin video quality or views.\n"
        "Check these 5 strict rules:\n"
        "1. COMEDY & VOICE: Must sound like a real, witty, sarcastic American pet speaking in FIRST PERSON ('I', 'my human'). "
        "Rewrite any robotic, generic, or documentary-like sentence immediately.\n"
        "2. LENGTH: Total words across all beats MUST be between 54 and 86 words. Trim fluff or tighten jokes if outside.\n"
        "3. STOCK VIDEO FEASIBILITY: Every shot's 'search_queries' MUST be simple 2-3 word real Pixabay queries containing "
        f"'{star['species_tag']}' (e.g., '{star['species_tag']} staring', 'funny {star['species_tag']}', '{star['species_tag']} eating'). "
        "Remove any fantasy, human-only, or unsearchable terms.\n"
        "4. VARIETY: Do not repeat the exact same search_query across consecutive shots.\n"
        "5. STRUCTURE: Keep 5-6 beats, 2 shots per beat, strong hook on beat 1, punchline + question on last beat, "
        "and a clean 2-5 word 'hook_overlay'.\n"
        "Return the COMPLETE, FIXED JSON object with two extra keys:\n"
        '  "brain_qa_score": integer from 1 to 10 (score AFTER your fixes),\n'
        '  "brain_qa_notes": "brief 1-sentence audit summary".'
    )

    auditor_user = (
        f"Star species lock: '{star['species_tag']}' ({star['star_animal']}).\n"
        f"Audit and upgrade this episode JSON:\n{json.dumps(draft, ensure_ascii=False)}"
    )

    return _call_groq_json(
        [
            {"role": "system", "content": auditor_system},
            {"role": "user", "content": auditor_user},
        ],
        temperature=0.35,
    )


def _sanitize_query(q: str, species: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", str(q or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    for banned in BANNED_QUERY_TERMS:
        if banned in cleaned:
            return ""
    words = cleaned.split()[:4]
    cleaned = " ".join(words)
    if species not in cleaned:
        cleaned = f"{species} {cleaned}".strip()
    return " ".join(cleaned.split()[:4])


def _normalize_and_validate(ep: dict, star: dict, angle: dict) -> tuple:
    """بوابة تحقق برمجية صارمة تضمن سلامة البنية وعدد الكلمات وقفل نوع الحيوان."""
    if not isinstance(ep, dict):
        return False, "Episode payload is not a JSON object."

    beats = ep.get("narration_beats")
    if not isinstance(beats, list) or not (4 <= len(beats) <= 7):
        return False, f"Invalid beats count: {len(beats) if isinstance(beats, list) else 'none'}."

    species = star["species_tag"]
    fallbacks = list(star["fallback_queries"])
    total_words = 0
    normalized_beats = []

    for b_idx, beat in enumerate(beats):
        if not isinstance(beat, dict):
            return False, f"Beat #{b_idx} is malformed."
        text = re.sub(r"\s+", " ", str(beat.get("text", "")).strip())
        # إزالة أي علامات مسرحية مثل [laughs] أو (sigh) حتى لا يقرأها الصوت الآلي
        text = re.sub(r"[\[\(].*?[\]\)]", "", text).strip()
        if len(text.split()) < 4:
            return False, f"Beat #{b_idx} spoken text too short."

        total_words += len(text.split())

        if b_idx == 0:
            pace = "hook"
        elif b_idx == len(beats) - 1:
            pace = "punchline"
        else:
            pace = str(beat.get("pace", "normal")).lower()
            if pace not in ("hook", "normal", "punchline"):
                pace = "normal"

        sfx = str(beat.get("sfx", "whoosh")).lower()
        if sfx not in ("pop", "whoosh", "boing", "none"):
            sfx = "whoosh"

        raw_shots = beat.get("shots")
        if not isinstance(raw_shots, list) or len(raw_shots) == 0:
            raw_shots = [{"search_queries": [fallbacks[b_idx % len(fallbacks)]]}]
        raw_shots = raw_shots[:2]
        if len(raw_shots) == 1:
            raw_shots.append({
                "search_queries": [fallbacks[(b_idx + 2) % len(fallbacks)]],
                "visual_expectation": f"close up of {star['star_animal']} reacting",
                "snap_zoom": False,
            })

        norm_shots = []
        for s_idx, sh in enumerate(raw_shots):
            raw_qs = sh.get("search_queries") if isinstance(sh, dict) else []
            if isinstance(raw_qs, str):
                raw_qs = [raw_qs]
            clean_qs = []
            for rq in (raw_qs or []):
                sq = _sanitize_query(rq, species)
                if sq and sq not in clean_qs:
                    clean_qs.append(sq)

            # ضمان وجود 3 مستويات بحث حقيقية دائماً لمنع أي فشل
            for fb in fallbacks:
                if len(clean_qs) >= 3:
                    break
                if fb not in clean_qs:
                    clean_qs.append(fb)
            if species not in clean_qs:
                clean_qs.append(species)

            norm_shots.append({
                "search_queries": clean_qs[:4],
                "visual_expectation": str(
                    (sh.get("visual_expectation") if isinstance(sh, dict) else "")
                    or f"real {star['star_animal']} at home"
                )[:140],
                "snap_zoom": bool(sh.get("snap_zoom", False)) if isinstance(sh, dict) else False,
            })

        normalized_beats.append({
            "text": text,
            "pace": pace,
            "sfx": sfx,
            "shots": norm_shots,
        })

    if not (config.MIN_SCRIPT_WORDS <= total_words <= config.MAX_SCRIPT_WORDS):
        return False, f"Total script words ({total_words}) outside optimal Shorts range ({config.MIN_SCRIPT_WORDS}-{config.MAX_SCRIPT_WORDS})."

    qa_score = int(ep.get("brain_qa_score") or 8)
    if qa_score < config.MIN_BRAIN_QA_SCORE:
        return False, f"Brain Auditor rejected draft (score={qa_score} < {config.MIN_BRAIN_QA_SCORE})."

    title = str(ep.get("title") or f"POV: Living With a Dramatic {star['star_animal'].title()}").strip()[:75]
    hook_overlay = str(ep.get("hook_overlay") or f"POV: {star['star_animal'].title()} Logic").strip()
    hook_overlay = " ".join(hook_overlay.split()[:6])
    desc = str(ep.get("description") or f"{title} #shorts #funnyanimals #{species}s").strip()
    if "#shorts" not in desc.lower():
        desc = f"{desc} #shorts"
    pinned = str(ep.get("pinned_comment") or "Be honest, am I wrong or is my human overreacting?").strip()
    fp = str(ep.get("topic_fingerprint") or f"{star['species_tag']}_{angle['format_type']}").strip()

    clean_episode = {
        "title": title,
        "hook_overlay": hook_overlay,
        "description": desc,
        "pinned_comment": pinned,
        "topic_fingerprint": fp,
        "format_type": angle["format_type"],
        "character_id": star["character_id"],
        "star_animal": star["star_animal"],
        "species_tag": species,
        "voice_id": star["voice_id"],
        "voice_rate": star["voice_rate"],
        "music_mood": angle["music_mood"],
        "narration_beats": normalized_beats,
        "word_count": total_words,
        "brain_qa_score": qa_score,
        "brain_qa_notes": str(ep.get("brain_qa_notes", "Passed smart audit.")),
    }
    return True, clean_episode


def generate_episode() -> dict:
    """يشغّل العقل المزدوج (الكاتب + المدقق الذكي) مع إعادة المحاولة تلقائياً حتى إخراج سيناريو مثالي."""
    history = load_history()
    recent_titles = [h.get("title", "") for h in history[-10:] if h.get("title")]
    season_ctx = get_us_season_context()
    trends = fetch_live_pet_trends()

    last_err = "Unknown generation failure."
    for attempt in range(1, 4):
        star, angle = _pick_fresh_combo(history)
        print(
            f"[Brain] Attempt {attempt}/3 | Star={star['star_animal']} | "
            f"Format={angle['format_type']} | Mood={angle['music_mood']}"
        )
        try:
            draft = _director_generate_draft(star, angle, season_ctx, trends, recent_titles)
            audited = _auditor_review_and_fix(draft, star)
            ok, result = _normalize_and_validate(audited, star, angle)
            if ok:
                print(
                    f"[Brain Auditor] APPROVED | Score={result['brain_qa_score']}/10 | "
                    f"Words={result['word_count']} | Title='{result['title']}' | "
                    f"Notes: {result['brain_qa_notes']}"
                )
                return result
            last_err = str(result)
            print(f"[Brain Auditor] Rejected attempt {attempt}: {last_err}")
        except Exception as e:
            last_err = str(e)
            print(f"[Brain] Attempt {attempt} error: {last_err}")

    raise RuntimeError(f"Smart Brain failed to produce a validated script after 3 attempts: {last_err}")
