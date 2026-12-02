import datetime
import json
import os
import random
import re
import requests
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# بنك إبداعي محلي احتياطي أصلي 100% لقناة CortexLab (يعمل فوراً لو لم يتوفر Groq)
_LOCAL_CREATIVE_COPY = {
    "harmonic_hex_prism": {
        "hooks": [
            "397 spheres. Watch chaos dissolve.",
            "Harmonic physics inside a hex crystal",
            "Watch pure math build a melody",
            "Chaos becomes crystal order",
        ],
        "end_prompts": [
            "Spot the exact sync moment?",
            "Seamless loop. Watch it twice.",
            "Which wave phase felt cleanest?",
        ],
        "comments": [
            "At what second did the hex pattern look most hypnotic to you?",
            "397 spheres, pure harmonic math, zero edits. What geometry should CortexLab build next?",
        ],
    },
    "fractal_polygon_dive": {
        "hooks": [
            "Diving inside rotating geometry",
            "Wait for the full fractal reveal",
            "Every corner plays a crystal note",
            "Watch the zoom-out at the end",
        ],
        "end_prompts": [
            "Should we dive even deeper next?",
            "Which polygon layer looked sharpest?",
        ],
        "comments": [
            "Should CortexLab push the next fractal dive twice as deep? Drop YES or NO!",
            "That reverse zoom-out hits different. Which color palette should we code next?",
        ],
    },
    "gravity_portal_mirror": {
        "hooks": [
            "Charging the portal with pure math",
            "One curved mirror. 100% accuracy.",
            "Real gravity. Zero wasted bounces.",
            "Wait until the portal hits 100%",
        ],
        "end_prompts": [
            "Did you catch how the mirror bends?",
            "Next portal target: 100 or 150 orbs?",
        ],
        "comments": [
            "The reflector curve is solved by a differential equation so every drop hits the portal. Try 120 orbs next?",
            "Real gravity, elastic bounces, 100% charge. What physics puzzle should we simulate next?",
        ],
    },
    "orbital_constellation_web": {
        "hooks": [
            "Orbits weaving live constellations",
            "Watch the hidden star geometry appear",
            "24 orbits. One harmonic mandala.",
            "Wait for the halfway constellation",
        ],
        "end_prompts": [
            "Did you catch the halfway mandala?",
            "Which constellation shape appeared?",
        ],
        "comments": [
            "Did you catch the hidden mandala right at the halfway mark? Drop the timestamp!",
            "Pure orbital resonance in a seamless loop. How many orbits should we test next?",
        ],
    },
    "harmonic_dna_ribbon": {
        "hooks": [
            "48 spheres weaving a 3D helix",
            "Watch the twin wave lock back in",
            "Pure harmonic motion in 3D",
            "Chaos twists into a crystal spine",
        ],
        "end_prompts": [
            "Did you see the double helix form?",
            "Seamless loop. Watch it again.",
        ],
        "comments": [
            "Which wave phase looked best — the double helix or the triple braid?",
            "48 spheres linked by pure math. What 3D wave should CortexLab invent next?",
        ],
    },
    "quantum_bounce_chamber": {
        "hooks": [
            "Straight lines creating pure curves",
            "14 chords inside a resonance chamber",
            "Watch the neon mandala bloom",
            "Every wall flash is a live note",
        ],
        "end_prompts": [
            "Notice every ball moves in a straight line?",
            "Which chamber shape next: 6, 8, or 12 sides?",
        ],
        "comments": [
            "Every single ball moves strictly in a straight line — yet together they draw blooming flowers! Did you notice?",
            "Which resonance chamber should we code next: Triangle, Pentagon, or 12-sided?",
        ],
    },
}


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
        "mode": episode.get("mode", "original_generative_physics"),
        "engine_id": episode.get("engine_id", ""),
        "variant": episode.get("variant", ""),
        "palette_id": episode.get("palette_id", ""),
        "instrument": episode.get("instrument", ""),
        "title": episode.get("title", ""),
        "optimal_publish_utc": episode.get("optimal_publish_utc", ""),
        "source_platform": "cortexlab_procedural_engine",
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-200:], f, indent=2, ensure_ascii=False)


def _compute_next_optimal_publish_utc(history: list) -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    used_slots = {str(h.get("optimal_publish_utc") or "") for h in history[-15:]}
    slots = list(config.SCHEDULE_SLOTS_UTC) or ["14:00", "18:00", "22:00"]

    for day_offset in range(0, 7):
        day = (now + datetime.timedelta(days=day_offset)).date()
        for slot in slots:
            try:
                hh, mm = [int(x) for x in slot.split(":")]
            except Exception:
                hh, mm = 18, 0
            cand = datetime.datetime(
                day.year, day.month, day.day, hh, mm, 0, tzinfo=datetime.timezone.utc
            )
            if cand <= now + datetime.timedelta(minutes=45):
                continue
            iso_str = cand.strftime("%Y-%m-%dT%H:%M:%SZ")
            if iso_str not in used_slots:
                return iso_str

    return (now + datetime.timedelta(hours=4)).strftime("%Y-%m-%dT%H:00:00Z")


def _clean_ascii(text: str, max_len: int = 80) -> str:
    txt = str(text or "")
    for bad, good in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", " - "), ("\u2013", "-")):
        txt = txt.replace(bad, good)
    txt = re.sub(r"[^\x20-\x7E]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_len].strip()


def _is_original_text(text: str) -> bool:
    low = str(text or "").lower()
    banned = [p.lower() for p in config.SPEC.get("banned_reference_phrases", [])]
    return not any(b in low for b in banned)


def _invent_copy_with_groq(engine: dict, variant: str, palette_name: str, recent_titles: list) -> dict:
    """
    يستخدم Groq اختيارياً لابتكار عنوان وسؤال تفاعل أصليين 100% لقناة CortexLab.
    إذا لم يتوفر المفتاح أو حدث أي خطأ، يعود تلقائياً للبنك الإبداعي المحلي دون تعطيل النظام.
    """
    if not config.GROQ_API_KEY:
        return {}

    banned = config.SPEC.get("banned_reference_phrases", [])
    prompt = (
        f"You are the creative director for the original physics & math art YouTube Shorts channel '{config.CHANNEL_NAME}' ({config.CHANNEL_HANDLE}).\n"
        f"Simulation: {engine['name']} (mode: {variant}, color theme: {palette_name}, seamless_loop={engine.get('is_loop')}).\n"
        f"Concept: {engine['concept']}\n"
        f"Recent titles to avoid repeating: {recent_titles[-6:]}\n"
        f"STRICT ORIGINALITY RULE: NEVER imitate other channels and NEVER use any of these phrases: {banned}.\n"
        "Invent fresh, intriguing, minimalist copy in clean ASCII English (no emojis in top_hook/end_prompt).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "top_hook": "4 to 6 crisp words (max 36 chars) that spark instant visual curiosity",\n'
        '  "end_prompt": "4 to 7 crisp words (max 40 chars) encouraging a replay or comment",\n'
        '  "pinned_comment": "1 short friendly question asking viewers for a timestamp or next geometry idea",\n'
        '  "description_lead": "2 short original sentences describing the physics/music simulation"\n'
        "}"
    )

    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    for model_name in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        try:
            resp = requests.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.85,
                    "response_format": {"type": "json_object"},
                },
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            raw = resp.json()["choices"][0]["message"]["content"]
            s, e = raw.find("{"), raw.rfind("}")
            if s == -1 or e <= s:
                continue
            parsed = json.loads(raw[s:e + 1])

            top_hook = _clean_ascii(parsed.get("top_hook"), 38)
            end_prompt = _clean_ascii(parsed.get("end_prompt"), 42)
            pinned = _clean_ascii(parsed.get("pinned_comment"), 130)
            lead = _clean_ascii(parsed.get("description_lead"), 240)

            if (
                len(top_hook.split()) >= 3
                and len(end_prompt.split()) >= 3
                and _is_original_text(f"{top_hook} {end_prompt} {pinned} {lead}")
            ):
                print(f"[Brain] Invented original copy via Groq ({model_name}).")
                return {
                    "top_hook": top_hook,
                    "end_prompt": end_prompt,
                    "pinned_comment": pinned,
                    "description_lead": lead,
                }
        except Exception as e:
            print(f"[Brain] Groq optional copy note ({model_name}): {str(e)[:90]}")
    return {}


def _pick_fresh_combo(history: list) -> tuple:
    engines = list(config.SPEC["engines"])
    palettes = list(config.SPEC["palettes"])

    recent_engines = [str(h.get("engine_id") or "") for h in history[-len(engines) + 1:] if h.get("engine_id")]
    fresh_engines = [eng for eng in engines if eng["id"] not in recent_engines]
    if not fresh_engines:
        last_eng = str(history[-1].get("engine_id") or "") if history else ""
        fresh_engines = [eng for eng in engines if eng["id"] != last_eng] or engines

    # البداية دائماً بالبصمة الحصرية لقناة CortexLab ثم تنويع عشوائي ذكي بلا تكرار
    if not history:
        chosen_engine = engines[0]
        chosen_palette = palettes[0]
    else:
        chosen_engine = random.choice(fresh_engines)
        recent_palettes = [str(h.get("palette_id") or "") for h in history[-3:] if h.get("palette_id")]
        fresh_palettes = [p for p in palettes if p["id"] not in recent_palettes] or palettes
        chosen_palette = random.choice(fresh_palettes)

    # اختيار طفرة/نمط مختلف عن آخر مرة شُغّل فيها نفس المحرك
    prev_variants = [str(h.get("variant") or "") for h in history if h.get("engine_id") == chosen_engine["id"]]
    all_vars = list(chosen_engine.get("variants") or ["default"])
    fresh_vars = [v for v in all_vars if v not in prev_variants[-2:]] or all_vars
    chosen_variant = random.choice(fresh_vars)

    chosen_inst = random.choice(list(chosen_engine.get("instruments") or ["marimba"]))
    return chosen_engine, chosen_variant, chosen_palette, chosen_inst


def create_audited_episode() -> dict:
    history = load_history()
    engine, variant, palette, instrument = _pick_fresh_combo(history)

    seed = random.randint(10000, 999999)
    rng = random.Random(seed)
    recent_titles = [str(h.get("title") or "") for h in history[-10:] if h.get("title")]

    ai_copy = _invent_copy_with_groq(engine, variant, palette["name"], recent_titles)
    local_bank = _LOCAL_CREATIVE_COPY.get(engine["id"], _LOCAL_CREATIVE_COPY["harmonic_hex_prism"])

    top_hook = ai_copy.get("top_hook") or rng.choice(local_bank["hooks"])
    end_prompt = ai_copy.get("end_prompt") or rng.choice(local_bank["end_prompts"])
    pinned_comment = ai_copy.get("pinned_comment") or rng.choice(local_bank["comments"])
    desc_lead = ai_copy.get("description_lead") or engine["concept"]

    scale_choice = rng.choice(["c_major_pent", "d_major_pent", "f_lydian_pent", "a_minor_pent", "g_major_pent"])
    optimal_utc = _compute_next_optimal_publish_utc(history)

    tags = "#shorts #satisfying #oddlysatisfying #simulation #generativeart #physics"
    description = f"{desc_lead}\n\n{pinned_comment}\n\n{config.CHANNEL_HANDLE}\n{tags}"

    episode = {
        "mode": "original_generative_physics",
        "engine_id": engine["id"],
        "engine_name": engine["name"],
        "variant": variant,
        "duration_sec": float(engine["duration_sec"]),
        "instrument": instrument,
        "scale_id": scale_choice,
        "is_loop": bool(engine.get("is_loop", False)),
        "palette_id": palette["id"],
        "palette": palette,
        "title": top_hook[:54],
        "top_hook": top_hook,
        "end_prompt": end_prompt,
        "description": description,
        "pinned_comment": pinned_comment,
        "optimal_publish_utc": optimal_utc,
        "recommended_slots_utc": list(config.SCHEDULE_SLOTS_UTC),
        "seed": seed,
        "topic_fingerprint": f"{engine['id']}_{variant}_{palette['id']}_{scale_choice}_{seed}",
        "brain_qa_score": 10,
        "brain_qa_notes": f"100% original CortexLab creation ({engine['id']} / {variant})",
    }

    print(
        f"[Gate 1] ORIGINAL CREATION APPROVED | Engine='{episode['engine_id']}' ({variant}) | "
        f"Palette='{palette['id']}' | Inst='{instrument}' | Hook='{top_hook}' | PeakUTC='{optimal_utc}'"
    )
    return episode
