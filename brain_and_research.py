import datetime
import json
import os
import random
import re
import requests
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
STRATEGY_FILE = "growth_strategy.json"

# أولوية عرض المحركات العلمية الأربع الجديدة أولاً إذا لم تُنتج بعد في سجل القناة
_PRIORITY_NEW_ENGINES = [
    "optical_caustics_chamber",
    "ellipse_focal_convergence",
    "chaos_butterfly_pendulums",
    "growth_resonance_arena",
]

# بنك إبداعي محلي أصلي 100% لجميع المحركات العشرة لقناة CortexLab
_LOCAL_CREATIVE_COPY = {
    "optical_caustics_chamber": {
        "hooks": [
            "1,000 rays inside a crystal mirror",
            "Watch light carve pure geometry",
            "From 1 ray to 1,000 glowing beams",
            "Pure optics coded from scratch",
        ],
        "end_prompts": [
            "Did you expect that light shape?",
            "Try 2,500 rays in the next lab?",
            "Which bounce looked sharpest?",
        ],
        "comments": [
            "Notice how 1,000 straight rays naturally curve into a razor-sharp caustic of light! Should CortexLab try 2,500 rays next?",
            "100% real optical reflection math coded in Python. Which mirror shape should we test next?",
        ],
    },
    "ellipse_focal_convergence": {
        "hooks": [
            "Every bounce meets one exact spot",
            "375 orbs. One mathematical target.",
            "Watch the ellipse reflection law",
            "Why whispering galleries really work",
        ],
        "end_prompts": [
            "Notice they arrive at the exact instant?",
            "Should we test 500 orbs next?",
            "Pure geometry. Zero missed targets.",
        ],
        "comments": [
            "No matter which direction an orb leaves Focus 1, every single one hits Focus 2 at the exact same millisecond! Did you know this law?",
            "Every bounce plays a live note before all orbs collide at the second focus. What geometric law should CortexLab prove next?",
        ],
    },
    "chaos_butterfly_pendulums": {
        "hooks": [
            "0.0002 degrees apart. Watch chaos.",
            "60 pendulums. One tiny difference.",
            "When order explodes into pure chaos",
            "The Butterfly Effect in real math",
        ],
        "end_prompts": [
            "At what second did chaos break out?",
            "Should we simulate 120 pendulums next?",
            "Tiny change. Massive difference.",
        ],
        "comments": [
            "All 60 double pendulums start just 0.0002 degrees apart — comment the exact second you saw them split!",
            "Real RK4 Lagrangian physics coded from scratch. Should we test a triple pendulum next?",
        ],
    },
    "growth_resonance_arena": {
        "hooks": [
            "Every bounce makes it grow faster",
            "Can it reach 100% chamber fill?",
            "Watch the pitch climb every impact",
            "Real gravity inside a crystal arena",
        ],
        "end_prompts": [
            "Did the final speedup satisfy you?",
            "Which chamber next: Triangle or 12-gon?",
            "100% fill. Pure elastic physics.",
        ],
        "comments": [
            "Each elastic bounce expands the orb and raises the musical pitch until the entire crystal arena fills! Which polygon next?",
            "Watch how the rhythm accelerates as the remaining space shrinks. Drop your favorite timestamp below!",
        ],
    },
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


def _load_growth_strategy() -> dict:
    """
    يقرأ توجيهات العقل الذكي (Stage 3) بشكل معزول وآمن 100%.
    إذا لم يوجد الملف أو كان تالفاً أو قديماً (> 14 يوماً)، يتم تجاهله بصمت دون أي عطل.
    """
    if not os.path.exists(STRATEGY_FILE):
        return {}
    try:
        with open(STRATEGY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        upd = str(data.get("updated_at_utc") or "")
        if upd:
            dt = datetime.datetime.fromisoformat(upd.replace("Z", "+00:00"))
            age_days = (datetime.datetime.now(datetime.timezone.utc) - dt).total_seconds() / 86400.0
            if age_days > 14.0:
                return {}
        return {
            "boosted_engines": [str(x) for x in (data.get("boosted_engines") or [])][:3],
            "boosted_palettes": [str(x) for x in (data.get("boosted_palettes") or [])][:3],
            "title_guidance": str(data.get("title_guidance") or "").strip()[:160],
        }
    except Exception:
        return {}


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
        "scale_id": episode.get("scale_id", ""),
        "combo_key": episode.get("combo_key", ""),
        "title": episode.get("title", ""),
        "optimal_publish_utc": episode.get("optimal_publish_utc", ""),
        "source_platform": "cortexlab_procedural_engine_v2",
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-300:], f, indent=2, ensure_ascii=False)


def _compute_next_optimal_publish_utc(history: list) -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    used_slots = {str(h.get("optimal_publish_utc") or "") for h in history[-20:]}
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
    for bad, good in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2014", " - "),
        ("\u2013", "-"),
    ):
        txt = txt.replace(bad, good)
    txt = re.sub(r"[^\x20-\x7E]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_len].strip()


def _is_original_text(text: str) -> bool:
    low = str(text or "").lower()
    banned = [p.lower() for p in config.SPEC.get("banned_reference_phrases", [])]
    return not any(b in low for b in banned)


def _invent_copy_with_groq(
    engine: dict,
    variant: str,
    palette_name: str,
    used_titles: set,
    title_guidance: str = "",
) -> dict:
    if not config.GROQ_API_KEY:
        return {}

    banned = config.SPEC.get("banned_reference_phrases", [])
    recent_list = list(used_titles)[-12:]
    guidance_line = (
        f"Analytics performance tip from past winners: {title_guidance}\n"
        if title_guidance
        else ""
    )
    prompt = (
        f"You are the creative science director for the original physics & math art YouTube Shorts channel '{config.CHANNEL_NAME}' ({config.CHANNEL_HANDLE}).\n"
        f"Simulation: {engine['name']} (science: {engine.get('science_tag', '')}, variant: {variant}, colors: {palette_name}, seamless_loop={engine.get('is_loop')}).\n"
        f"Concept: {engine['concept']}\n"
        f"{guidance_line}"
        f"Already used titles (DO NOT repeat or paraphrase closely): {recent_list}\n"
        f"STRICT ORIGINALITY RULE: NEVER imitate other channels and NEVER use any of these phrases: {banned}.\n"
        "Invent fresh, intriguing, educational-yet-minimalist copy in clean ASCII English (no emojis in top_hook/end_prompt).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "top_hook": "4 to 6 crisp words (max 36 chars) sparking instant curiosity",\n'
        '  "end_prompt": "4 to 7 crisp words (max 40 chars) encouraging a replay or comment",\n'
        '  "pinned_comment": "1 short friendly question asking viewers about the science moment or next simulation",\n'
        '  "description_lead": "2 short original educational sentences explaining the physics/math law behind this simulation"\n'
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
                    "temperature": 0.88,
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
            pinned = _clean_ascii(parsed.get("pinned_comment"), 145)
            lead = _clean_ascii(parsed.get("description_lead"), 260)

            if (
                len(top_hook.split()) >= 3
                and len(end_prompt.split()) >= 3
                and top_hook.lower() not in used_titles
                and _is_original_text(f"{top_hook} {end_prompt} {pinned} {lead}")
            ):
                print(f"[Brain] Invented original scientific copy via Groq ({model_name}).")
                return {
                    "top_hook": top_hook,
                    "end_prompt": end_prompt,
                    "pinned_comment": pinned,
                    "description_lead": lead,
                }
        except Exception as e:
            print(f"[Brain] Groq optional copy note ({model_name}): {str(e)[:90]}")
    return {}


def _pick_fresh_combo(history: list, exclude_engine_ids: set = None, strategy: dict = None) -> tuple:
    """
    ذاكرة صارمة ضد التكرار (Anti-Repetition Memory v2 + Stage 3 Guidance):
    1) تمنع إعادة أي محرك قبل استكمال جميع المحركات التسعة الأخرى (حماية YPP).
    2) تعطي أولوية للمحركات العلمية الجديدة الأربع التي لم تُعرض بعد.
    3) تستفيد من توجيهات Stage 3 فقط ضمن المحركات والألوان غير المكررة.
    """
    exclude_ids = set(exclude_engine_ids or set())
    strategy = strategy or {}
    boosted_eng_ids = set(strategy.get("boosted_engines") or [])
    boosted_pal_ids = set(strategy.get("boosted_palettes") or [])

    all_engines = list(config.SPEC["engines"])
    palettes = list(config.SPEC["palettes"])
    eligible = [e for e in all_engines if e["id"] not in exclude_ids] or all_engines

    all_seen_engines = {str(h.get("engine_id") or "") for h in history if h.get("engine_id")}
    recent_window = max(1, len(all_engines) - 1)
    recent_engines = [
        str(h.get("engine_id") or "") for h in history[-recent_window:] if h.get("engine_id")
    ]

    unrun_priority = [
        e for e in eligible
        if e["id"] in _PRIORITY_NEW_ENGINES and e["id"] not in all_seen_engines
    ]
    if unrun_priority:
        unrun_priority.sort(key=lambda e: _PRIORITY_NEW_ENGINES.index(e["id"]))
        chosen_engine = unrun_priority[0]
    else:
        fresh_engines = [e for e in eligible if e["id"] not in recent_engines]
        if not fresh_engines:
            last_eng = str(history[-1].get("engine_id") or "") if history else ""
            fresh_engines = [e for e in eligible if e["id"] != last_eng] or eligible
        boosted_fresh = [e for e in fresh_engines if e["id"] in boosted_eng_ids]
        if boosted_fresh and random.random() < 0.65:
            chosen_engine = random.choice(boosted_fresh)
            print(f"[Brain] Stage 3 Boost applied safely (diversity preserved): '{chosen_engine['id']}'.")
        else:
            chosen_engine = random.choice(fresh_engines)

    seen_combos = set()
    for h in history:
        ck = str(h.get("combo_key") or "")
        if ck:
            seen_combos.add(ck)
        elif h.get("engine_id") and h.get("palette_id"):
            seen_combos.add(f"{h.get('engine_id')}|{h.get('variant', '')}|{h.get('palette_id')}")

    recent_palettes = [str(h.get("palette_id") or "") for h in history[-4:] if h.get("palette_id")]
    prev_variants = [
        str(h.get("variant") or "") for h in history if h.get("engine_id") == chosen_engine["id"]
    ]
    all_vars = list(chosen_engine.get("variants") or ["default"])
    fresh_vars = [v for v in all_vars if v not in prev_variants[-2:]] or all_vars

    fresh_pairs = []
    for v in fresh_vars:
        for p in palettes:
            if p["id"] in recent_palettes:
                continue
            key = f"{chosen_engine['id']}|{v}|{p['id']}"
            if key not in seen_combos:
                fresh_pairs.append((v, p))

    if not fresh_pairs:
        for v in all_vars:
            for p in palettes:
                key = f"{chosen_engine['id']}|{v}|{p['id']}"
                if key not in seen_combos:
                    fresh_pairs.append((v, p))

    if fresh_pairs:
        boosted_pairs = [vp for vp in fresh_pairs if vp[1]["id"] in boosted_pal_ids]
        if boosted_pairs and random.random() < 0.60:
            chosen_variant, chosen_palette = random.choice(boosted_pairs)
        else:
            chosen_variant, chosen_palette = random.choice(fresh_pairs)
    else:
        chosen_variant = random.choice(fresh_vars)
        chosen_palette = random.choice([p for p in palettes if p["id"] not in recent_palettes] or palettes)

    chosen_inst = random.choice(list(chosen_engine.get("instruments") or ["marimba"]))
    return chosen_engine, chosen_variant, chosen_palette, chosen_inst


def create_audited_episode(exclude_engine_ids: set = None) -> dict:
    history = load_history()
    strategy = _load_growth_strategy()
    engine, variant, palette, instrument = _pick_fresh_combo(
        history,
        exclude_engine_ids=exclude_engine_ids,
        strategy=strategy,
    )

    seed = random.randint(10000, 999999)
    rng = random.Random(seed)
    used_titles = {str(h.get("title") or "").strip().lower() for h in history if h.get("title")}

    ai_copy = _invent_copy_with_groq(
        engine,
        variant,
        palette["name"],
        used_titles,
        title_guidance=strategy.get("title_guidance", ""),
    )
    local_bank = _LOCAL_CREATIVE_COPY.get(engine["id"], _LOCAL_CREATIVE_COPY["harmonic_hex_prism"])

    fresh_local_hooks = [h for h in local_bank["hooks"] if h.lower() not in used_titles] or local_bank["hooks"]
    top_hook = ai_copy.get("top_hook") or rng.choice(fresh_local_hooks)
    end_prompt = ai_copy.get("end_prompt") or rng.choice(local_bank["end_prompts"])
    pinned_comment = ai_copy.get("pinned_comment") or rng.choice(local_bank["comments"])
    desc_lead = ai_copy.get("description_lead") or engine["concept"]

    scale_choice = rng.choice([
        "c_major_pent",
        "d_major_pent",
        "f_lydian_pent",
        "a_minor_pent",
        "g_major_pent",
        "e_minor_pent",
    ])
    optimal_utc = _compute_next_optimal_publish_utc(history)
    combo_key = f"{engine['id']}|{variant}|{palette['id']}"

    science_tag = str(engine.get("science_tag") or "GENERATIVE PHYSICS LAB")
    tags = "#shorts #physics #maths #satisfying #simulation #generativeart"
    description = (
        f"{desc_lead}\n\n"
        f"Lab Concept: {engine['name']} ({science_tag})\n"
        f"100% original Python physics simulation & synthesized audio — zero reused footage.\n\n"
        f"{pinned_comment}\n\n"
        f"{config.CHANNEL_HANDLE}\n{tags}"
    )

    episode = {
        "mode": "original_generative_physics_v2",
        "engine_id": engine["id"],
        "engine_name": engine["name"],
        "science_tag": science_tag,
        "variant": variant,
        "combo_key": combo_key,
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
        "brain_qa_notes": f"100% original CortexLab scientific simulation ({combo_key})",
    }

    print(
        f"[Gate 1] ORIGINAL LAB CREATION APPROVED | Engine='{episode['engine_id']}' ({variant}) | "
        f"Palette='{palette['id']}' | Inst='{instrument}' | Hook='{top_hook}' | PeakUTC='{optimal_utc}'"
    )
    return episode
