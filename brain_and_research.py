import datetime
import json
import os
import random
import re
import subprocess
import urllib.parse
import requests
import config

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

# خريطة المواسم والذروات الأمريكية على مدار شهور السنة
MONTHLY_US_THEMES = {
    1: "New Year resolutions (quitting the gym in 3 minutes), post-holiday bills, freezing winter mornings, Dry January drama",
    2: "Super Bowl snack heists, Valentine's Day third-wheeling drama, winter cabin fever, overpriced dinner dates",
    3: "Spring cleaning chaos, Daylight Saving sleep deprivation, March Madness shouting, St. Patrick's Day",
    4: "April Fools pranks gone wrong, US Tax Season panic, spring allergies, rainy muddy paws inside the house",
    5: "Memorial Day BBQ grill theft, overly intense yard work, summer heat starting, Mother's Day chaos",
    6: "Summer vacation road trips, cranking the AC thermostat wars, pool party disasters, Father's Day",
    7: "4th of July fireworks drama, extreme summer heatwaves, iced coffee obsession, beach sand everywhere",
    8: "Back-to-school panic, late summer laziness, air conditioner breaking down, airport travel nightmares",
    9: "Pumpkin spice latte madness, Labor Day weekend ending, football season yelling, early fall hoodies",
    10: "Ridiculous Halloween pet costumes, candy bowl theft, spooky house noises at 3 AM, autumn leaves",
    11: "Thanksgiving turkey heist, chaotic family dinner guests, Black Friday shopping stampedes, travel delays",
    12: "Destroying the Christmas tree, Secret Santa terrible gifts, holiday houseguests stealing the couch, freezing snow, New Year's Eve chaos",
}

DAY_OF_WEEK_VIBES = {
    0: "Monday morning disbelief, hating alarms, desperate caffeine energy",
    1: "Tuesday awkward everyday chaos and petty complaints",
    2: "Midweek meltdown, ridiculous courtroom excuses, dramatic overreactions",
    3: "Thursday fake productivity and plotting weekend mischief",
    4: "Friday freedom energy, reckless spending, chaotic weekend plans",
    5: "Saturday errands, vet/groomer betrayal, noisy houseguests, shopping drama",
    6: "Sunday scaries, refusing to move from the couch, dreading tomorrow",
}

# أماكن متنوعة لكسر تكرار الخلفية في قالب التقييمات وقالب الفلاش باك
REVIEW_LOCATIONS = [
    "the neighborhood veterinary clinic",
    "a fancy pet grooming spa",
    "their human owner's living room and kitchen",
    "a crowded airport boarding gate",
    "a luxury pet-friendly hotel",
    "the grocery store pet-food aisle",
    "a chaotic family holiday dinner party",
    "a suburban backyard barbecue",
    "a drive-thru fast food window",
    "a noisy weekend car road trip",
]

COURT_OFFENSES = [
    "toppling the fully decorated holiday tree at 3:04 AM",
    "eating an entire unattended rotisserie chicken off the kitchen counter",
    "shredding the brand-new living room sofa into confetti",
    "calling 911 because the bottom of the food bowl became visible",
    "stealing the warm spot on the couch from a visiting guest",
    "staging a midnight zoomies sprint across the sleeping owner's face",
    "knocking an expensive smartphone straight into a full water bowl",
    "locking the human outside in the freezing rain to steal snacks",
    "unplugging the Wi-Fi router during an important video call",
    "raiding the grocery bags before the human even took off their shoes",
]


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
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "filename": filename,
        "title": episode.get("title", ""),
        "format_type": episode.get("format_type", ""),
        "character_id": episode.get("character_id", ""),
        "location": episode.get("location", ""),
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    # الاحتفاظ بآخر 60 حلقة لمنع تكرار الأفكار على المدى الطويل
    history = history[-60:]
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def get_seasonal_and_day_context() -> dict:
    """يقرأ التاريخ الحالي تلقائياً لربط الكوميديا بالموسم الأمريكي وأيام الأسبوع."""
    now = datetime.datetime.now(datetime.timezone.utc)
    month = now.month
    day = now.day
    weekday = now.weekday()

    # إذا كنا في آخر 3 أيام من الشهر نبدأ بالتلميح لموسم الشهر القادم (مثل نهاية نوفمبر -> ديسمبر)
    next_month = 1 if month == 12 else month + 1
    seasonal_note = MONTHLY_US_THEMES[month]
    if day >= 28:
        seasonal_note += f" | ALSO trending early next-month hype: {MONTHLY_US_THEMES[next_month]}"

    return {
        "date_str": now.strftime("%B %d, %Y"),
        "day_name": now.strftime("%A"),
        "day_vibe": DAY_OF_WEEK_VIBES[weekday],
        "seasonal_themes": seasonal_note,
    }


def fetch_live_outlier_trends() -> str:
    """يصطاد أحدث فيديوهات كوميديا الحيوانات (آخر 30 يوماً) ويفلترها بالمشاهدات والمدة."""
    query = random.choice(config.TREND_QUERIES)
    encoded_q = urllib.parse.quote_plus(query)
    # sp=EgIIBA%3D%3D يفلتر نتائج يوتيوب لآخر 30 يوماً فقط (This Month)
    search_targets = [
        f"https://www.youtube.com/results?search_query={encoded_q}&sp=EgIIBA%3D%3D",
        f"ytsearch12:{query}",
    ]

    outliers = []
    for target in search_targets:
        try:
            cmd = [
                "yt-dlp",
                "--flat-playlist",
                "--dump-json",
                "--playlist-end", "12",
                "--no-warnings",
                target,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            for line in res.stdout.strip().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                title = (item.get("title") or "").strip()
                views = item.get("view_count") or 0
                duration = item.get("duration") or 0

                if not title:
                    continue
                if duration and duration > 65:
                    continue
                outliers.append((int(views), title))

            if outliers:
                break
        except Exception as e:
            print(f"[Research] Trend scan fallback ({e})")

    if outliers:
        outliers.sort(key=lambda x: x[0], reverse=True)
        top = outliers[:6]
        formatted = [f"{title} ({views:,} views)" if views > 0 else title for views, title in top]
        return " | ".join(formatted)

    return (
        "Guilty dog on trial for eating holiday dinner | Dramatic cat leaving a 1-star review of the vet | "
        "POV your pet judges your life choices at 3 AM"
    )


def _extract_json(raw_text: str) -> dict:
    """يستخرج كائن JSON بأمان حتى مع وسوم التفكير أو التنسيق الإضافي."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No valid JSON object found: {cleaned[:160]}")
    return json.loads(cleaned[start:end + 1])


def _discover_groq_models() -> list:
    try:
        resp = requests.get(
            f"{GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        excluded = ("whisper", "tts", "guard", "embed", "audio", "orpheus", "playai", "vision")
        models = []
        for item in resp.json().get("data", []):
            mid = item.get("id", "")
            if mid and not any(bad in mid.lower() for bad in excluded):
                models.append(mid)
        return models
    except Exception as e:
        print(f"[Brain] Could not list Groq models: {e}")
        return []


def _request_completion(url: str, api_key: str, model: str, system_prompt: str, user_prompt: str, extra_headers=None) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.88,
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=55)
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp = requests.post(url, headers=headers, json=payload, timeout=55)

    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:220]}")

    content = resp.json()["choices"][0]["message"]["content"]
    return _extract_json(content)


def _call_llm(system_prompt: str, user_prompt: str) -> dict:
    if config.GROQ_API_KEY:
        tried = set()
        for model in GROQ_PREFERRED_MODELS:
            tried.add(model)
            try:
                print(f"[Brain] Calling Groq ({model})...")
                return _request_completion(
                    f"{GROQ_BASE_URL}/chat/completions",
                    config.GROQ_API_KEY,
                    model,
                    system_prompt,
                    user_prompt,
                )
            except Exception as e:
                print(f"[Brain] Groq ({model}) failed: {e}")

        discovered = [m for m in _discover_groq_models() if m not in tried]
        for model in discovered[:4]:
            try:
                print(f"[Brain] Calling auto-discovered Groq ({model})...")
                return _request_completion(
                    f"{GROQ_BASE_URL}/chat/completions",
                    config.GROQ_API_KEY,
                    model,
                    system_prompt,
                    user_prompt,
                )
            except Exception as e:
                print(f"[Brain] Auto-discovered Groq ({model}) failed: {e}")

    if config.OPENROUTER_API_KEY:
        try:
            print("[Brain] Calling OpenRouter (openrouter/free)...")
            return _request_completion(
                "https://openrouter.ai/api/v1/chat/completions",
                config.OPENROUTER_API_KEY,
                "openrouter/free",
                system_prompt,
                user_prompt,
                extra_headers={"HTTP-Referer": "https://github.com/paw-comedy-engine"},
            )
        except Exception as e:
            print(f"[Brain] OpenRouter failed: {e}")

    raise RuntimeError("All LLM providers failed. Check GROQ_API_KEY in GitHub Secrets.")


def _pick_next_format_and_character(history: list) -> tuple:
    """يبدّل تلقائياً بين المحاكمة والتقييمات وينوّع الشخصيات لمنع أي تكرار."""
    last_format = history[-1].get("format_type") if history else None
    format_type = "one_star_review" if last_format == "pet_court" else "pet_court"

    recent_chars = [h.get("character_id") for h in history[-2:]]
    all_chars = list(config.CHARACTER_BIBLE.keys())
    available_chars = [c for c in all_chars if c not in recent_chars] or all_chars
    char_id = random.choice(available_chars)

    return format_type, char_id


def _validate_episode(data: dict, recent_fingerprints: set) -> bool:
    if not isinstance(data, dict):
        return False
    required = ("title", "description", "pinned_comment", "topic_fingerprint", "location", "narration_beats")
    for key in required:
        if not data.get(key):
            return False

    fp = str(data["topic_fingerprint"]).strip().lower()
    if fp in recent_fingerprints:
        print(f"[Brain] Rejected duplicate topic fingerprint: {fp}")
        return False

    beats = data["narration_beats"]
    if not isinstance(beats, list) or not (5 <= len(beats) <= 8):
        print(f"[Brain] Invalid narration_beats count: {len(beats) if isinstance(beats, list) else 'N/A'}")
        return False

    total_shots = 0
    for beat in beats:
        if not isinstance(beat, dict):
            return False
        if not str(beat.get("text", "")).strip():
            return False
        shots = beat.get("shots")
        if not isinstance(shots, list) or not (2 <= len(shots) <= 4):
            return False
        for sh in shots:
            if not isinstance(sh, dict) or not str(sh.get("image_prompt", "")).strip():
                return False
            total_shots += 1

    if not (config.TARGET_MIN_SHOTS <= total_shots <= config.TARGET_MAX_SHOTS):
        print(f"[Brain] Total shots ({total_shots}) outside optimal range {config.TARGET_MIN_SHOTS}-{config.TARGET_MAX_SHOTS}.")
        return False

    return True


def generate_episode() -> dict:
    """يولد حلقة كوميدية أمريكية أصلية بإيقاع 18-21 لقطة متغيرة السرعة ومنفصلة عن تقطيع الصوت."""
    history = load_history()
    format_type, char_id = _pick_next_format_and_character(history)
    char = config.CHARACTER_BIBLE[char_id]
    seasonal = get_seasonal_and_day_context()
    live_trends = fetch_live_outlier_trends()

    recent_titles = [h.get("title", "") for h in history[-15:]]
    recent_fingerprints = {str(h.get("topic_fingerprint", "")).strip().lower() for h in history[-25:]}
    recent_locations = {str(h.get("location", "")).strip().lower() for h in history[-6:]}

    # اختيار بيئة أو قضية جديدة لم تُستخدم مؤخراً
    if format_type == "pet_court":
        seed_options = [o for o in COURT_OFFENSES if o.lower() not in recent_locations] or COURT_OFFENSES
        chosen_seed = random.choice(seed_options)
        format_instructions = f"""FORMAT: PET COURTROOM / POLICE INTERROGATION WITH CRIME-SCENE FLASHBACKS.
- Premise inspiration (make it fresh & hilarious): {char['name']} is on trial or under interrogation for: {chosen_seed} (tie in current seasonal vibes if it makes it funnier!).
- DO NOT keep all shots inside a boring courtroom! Cut rapidly between the dramatic courtroom (stern owl/bulldog judge, nervous cat lawyer, innocent-looking defendant) AND hilarious FLASHBACK evidence shots from the actual crime scene (kitchen, living room, backyard, holiday tree, etc.).
- End with an unexpected hilarious verdict or plot twist that loops straight back into the opening hook."""
    else:
        loc_options = [l for l in REVIEW_LOCATIONS if l.lower() not in recent_locations] or REVIEW_LOCATIONS
        chosen_seed = random.choice(loc_options)
        format_instructions = f"""FORMAT: PET LEAVING A SAVAGE 1-STAR REVIEW.
- Premise inspiration (make it fresh & hilarious): {char['name']} is writing a dramatic, entitled 1-star Yelp-style review of: {chosen_seed} (tie in current seasonal vibes if it makes it funnier!).
- Every absurd complaint must cut rapidly to exaggerated visual proof of what REALLY happened vs. what the pet claims.
- End with a petty final rating twist that loops cleanly back into the opening hook."""

    system_prompt = f"""You are an elite viral US YouTube Shorts comedy writer and visual director.
Your goal is maximum US audience retention (Watch Time > 100% via seamless loop), big laughs, and high comments.

STRICT SAFETY & MONETIZATION RULES:
1. 100% FAMILY-FRIENDLY (G-RATED): Zero NSFW, zero profanity, zero violence, zero dark/sad animal abuse. Pure wholesome chaotic comedy.
2. ORIGINALITY: Never repeat any recent episode topics or titles.
3. VOICE & PACING: Write 6 or 7 natural, punchy spoken narration beats (total ~75-95 words so the final video lands around 27-35 seconds).
   - Beat 1 MUST be an instant 3-second HOOK (no "Hey guys", start right in the chaos).
   - Final beat MUST finish cleanly on a complete punchline that naturally loops back into Beat 1.
4. DECOUPLED FAST VISUALS (CRITICAL):
   - Every single narration beat MUST contain EXACTLY 3 distinct visual shots (so 6 beats = 18 shots, or 7 beats = 21 shots).
   - Vary camera angles aggressively across consecutive shots: wide establishing shot -> medium action -> extreme close-up on eyes -> over-the-shoulder -> crime-scene flashback -> shocked reaction.
   - ALWAYS keep the main character visually identical by including this exact anchor in shots featuring them:
     "{char['visual_anchor']}"
   - Keep the main subject centered in the frame (safe for vertical 9:16 framing), photorealistic 8k cinematic photography, dramatic lighting, expressive faces, ZERO text or letters inside images.
   - Mark `"snap_zoom": true` on 4 to 6 key comedic punchline/reaction shots (never two shots in a row) so the editor applies a comedic snap punch-in zoom.

{format_instructions}

Return ONLY valid JSON matching this EXACT schema:
{{
  "title": "Punchy US Shorts title under 55 chars with 1 emoji",
  "description": "2 short hilarious lines + 1 playful debate/poll question to spark US comments + 5 relevant hashtags including #shorts #funnyanimals",
  "pinned_comment": "A funny engagement-bait question in the pet's voice",
  "location": "Main setting/crime scene name",
  "topic_fingerprint": "short-unique-kebab-case-slug",
  "narration_beats": [
    {{
      "beat_id": 1,
      "pace": "hook",
      "text": "Natural punchy spoken line (10-16 words).",
      "shots": [
        {{
          "shot_type": "normal",
          "snap_zoom": false,
          "image_prompt": "Detailed photorealistic prompt with camera angle, lighting, centered subject, NO text"
        }},
        {{
          "shot_type": "flashback",
          "snap_zoom": false,
          "image_prompt": "Next distinct camera angle or comedic evidence moment, photorealistic, NO text"
        }},
        {{
          "shot_type": "punchline",
          "snap_zoom": true,
          "image_prompt": "Hilarious close-up reaction shot, photorealistic, NO text"
        }}
      ]
    }}
  ]
}}"""

    user_prompt = (
        f"Today is {seasonal['date_str']} ({seasonal['day_name']}).\n"
        f"Day vibe: {seasonal['day_vibe']}.\n"
        f"Current US seasonal themes: {seasonal['seasonal_themes']}.\n"
        f"Fresh viral pet comedy inspiration from the past 30 days (learn the comedic energy, do NOT copy): {live_trends}.\n"
        f"Lead character: {char['name']} ({char['personality']}).\n"
        f"AVOID repeating any of these recent titles: {recent_titles[-10:]}.\n"
        f"Generate 6 or 7 narration_beats with EXACTLY 3 shots per beat (18 to 21 total shots). "
        f"Use pace='hook' for beat 1, pace='punchline' for the last beat, and pace='normal' for middle beats."
    )

    for attempt in range(1, 4):
        data = _call_llm(system_prompt, user_prompt)
        if _validate_episode(data, recent_fingerprints):
            data["format_type"] = format_type
            data["character_id"] = char_id
            data["voice_id"] = char["voice"]
            total_shots = sum(len(b["shots"]) for b in data["narration_beats"])
            print(
                f"[Brain] Episode ready: '{data['title']}' | format={format_type} | "
                f"char={char['name']} | beats={len(data['narration_beats'])} | shots={total_shots}"
            )
            return data
        print(f"[Brain] Episode failed validation (attempt {attempt}/3), retrying...")

    raise ValueError("LLM failed to produce a valid 18-21 shot episode after 3 attempts.")
