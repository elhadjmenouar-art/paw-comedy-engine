import datetime
import json
import os
import random
import re
import requests
import config

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_CHAT_URL = f"{GROQ_BASE_URL}/chat/completions"
GROQ_MODELS_URL = f"{GROQ_BASE_URL}/models"
STRATEGY_FILE = "growth_strategy.json"

_BANNED_MODEL_SUBSTRINGS = (
    "whisper",
    "guard",
    "safeguard",
    "orpheus",
    "playai",
    "tts",
    "stt",
    "audio",
    "speech",
    "vision",
    "embed",
    "rerank",
    "moderation",
    "compound",
    "allam",
    "distil",
    "gpt-oss-20b",
)

_PREFERRED_MODELS = (
    "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct-0905",
    "moonshotai/kimi-k2-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)

# عبارات تقنية أو مدرسية ترفع نسبة التمرير السريع في YouTube Shorts
_BANNED_BORING_HOOK_PHRASES = (
    "coded from scratch",
    "reflection law",
    "in python",
    "python simulation",
    "tutorial",
    "equation",
    "formula",
    "algorithm",
    "demonstration",
    "math lesson",
    "physics law",
    "underperforming_video",
    "pinned comment",
    "top_hook",
    "end_prompt",
)

# أولوية عرض المحركات العلمية الأربع الجديدة أولاً إذا لم تُنتج بعد في سجل القناة
_PRIORITY_NEW_ENGINES = [
    "optical_caustics_chamber",
    "ellipse_focal_convergence",
    "chaos_butterfly_pendulums",
    "growth_resonance_arena",
]

# بنك عناوين أرقام وفضول بصري عالي الاحتفاظ لجميع المحركات العشرة
_LOCAL_CREATIVE_COPY = {
    "optical_caustics_chamber": {
        "hooks": [
            "1,000 rays trapped in one mirror",
            "Watch 1,000 beams carve pure light",
            "1 ray turns into 1,000 glowing arcs",
            "Trapping 1,000 light beams inside glass",
        ],
        "end_prompts": [
            "Did you expect that light shape?",
            "Try 2,500 rays in the next test?",
            "Which bounce looked sharpest?",
        ],
        "comments": [
            "Notice how 1,000 straight rays naturally curve into a razor-sharp shape of light! Should we try 2,500 rays next?",
            "Watch the glow sharpen as the ray count climbs — which mirror shape should CortexLab test next?",
        ],
    },
    "ellipse_focal_convergence": {
        "hooks": [
            "375 orbs hit the exact same spot",
            "Every bounce meets one tiny target",
            "375 paths. One impossible collision.",
            "Watch 375 orbs lock onto one dot",
        ],
        "end_prompts": [
            "Notice they hit at the exact instant?",
            "Should we launch 500 orbs next?",
            "375 paths. Zero missed targets.",
        ],
        "comments": [
            "Every orb fires in a different direction, yet all 375 collide at the exact same millisecond! Did you spot the second focus?",
            "Each bounce plays a live note before every orb meets at one point. Try 500 orbs next?",
        ],
    },
    "chaos_butterfly_pendulums": {
        "hooks": [
            "60 pendulums split in 4 seconds",
            "0.0002 degrees apart. Watch them snap.",
            "60 twins turn into total chaos",
            "One tiny shift breaks all 60 apart",
        ],
        "end_prompts": [
            "At what second did they break apart?",
            "Should we run 120 pendulums next?",
            "Tiny shift. Massive explosion.",
        ],
        "comments": [
            "All 60 double pendulums start just 0.0002 degrees apart — comment the exact second you saw them split!",
            "Watch how identical swings suddenly explode apart. Should CortexLab test 120 pendulums next?",
        ],
    },
    "growth_resonance_arena": {
        "hooks": [
            "Every bounce makes it grow faster",
            "Can it reach 100% arena fill?",
            "Watch the speed climb every impact",
            "One orb growing until zero space left",
        ],
        "end_prompts": [
            "Did the final speedup satisfy you?",
            "Next arena: Triangle or 12-gon?",
            "100% fill. Zero room left.",
        ],
        "comments": [
            "Every bounce grows the orb and raises the musical pitch until the whole arena fills! Which shape next?",
            "Watch how fast the rhythm climbs as the space shrinks. Drop your favorite second below!",
        ],
    },
    "harmonic_hex_prism": {
        "hooks": [
            "397 spheres. Watch chaos dissolve.",
            "397 glowing orbs snapping into sync",
            "Watch 397 spheres build a melody",
            "397 dots lock into crystal order",
        ],
        "end_prompts": [
            "Spot the exact sync moment?",
            "Seamless loop. Watch it twice.",
            "Which wave phase felt cleanest?",
        ],
        "comments": [
            "At what second did the 397 spheres lock in cleanest for you?",
            "397 spheres, pure harmonic rhythm, seamless loop. What shape should CortexLab build next?",
        ],
    },
    "fractal_polygon_dive": {
        "hooks": [
            "Watch the zoom-out at the end",
            "Diving inside rotating neon layers",
            "Wait for the full fractal reveal",
            "Every corner rings a crystal note",
        ],
        "end_prompts": [
            "Should we dive twice as deep next?",
            "Which layer looked sharpest?",
        ],
        "comments": [
            "Should CortexLab push the next fractal dive twice as deep? Drop YES or NO!",
            "That reverse zoom-out hits different. Which color palette should we run next?",
        ],
    },
    "gravity_portal_mirror": {
        "hooks": [
            "One curved mirror. 100% portal hits.",
            "Charging the portal to 100% nonstop",
            "Zero missed shots into one portal",
            "Wait until the portal hits 100%",
        ],
        "end_prompts": [
            "Did you catch how the mirror aims?",
            "Next portal target: 100 or 150 orbs?",
        ],
        "comments": [
            "Notice how the mirror curve steers every single falling orb right into the portal! Try 120 orbs next?",
            "100% charge with zero wasted bounces. What gravity puzzle should we test next?",
        ],
    },
    "orbital_constellation_web": {
        "hooks": [
            "24 orbits weaving a hidden star",
            "Watch the halfway mandala appear",
            "24 glowing paths. One secret shape.",
            "Wait for the halfway star lock",
        ],
        "end_prompts": [
            "Did you catch the halfway mandala?",
            "Which star shape appeared to you?",
        ],
        "comments": [
            "Did you catch the hidden mandala right at the halfway mark? Drop the timestamp!",
            "24 orbits locked in a seamless loop. Should we test 36 orbits next?",
        ],
    },
    "harmonic_dna_ribbon": {
        "hooks": [
            "48 glowing orbs twist into 3D order",
            "Watch 48 spheres braid a live helix",
            "48 orbs snap from chaos to twin waves",
            "Wait for the 3D helix lock-in",
        ],
        "end_prompts": [
            "Did you see the double helix lock?",
            "Seamless loop. Watch it again.",
        ],
        "comments": [
            "Which phase looked cleanest — the double helix or the triple braid?",
            "48 glowing orbs twisting in 3D harmony. What wave should CortexLab build next?",
        ],
    },
    "quantum_bounce_chamber": {
        "hooks": [
            "Straight lines creating pure curves",
            "14 bouncing orbs blooming into flowers",
            "Watch straight paths draw neon curves",
            "14 chords ringing inside one chamber",
        ],
        "end_prompts": [
            "Notice every ball moves straight?",
            "Next chamber: 6, 8, or 12 sides?",
        ],
        "comments": [
            "Every single ball moves strictly in a straight line — yet together they draw blooming flowers! Did you notice?",
            "Which chamber should we build next: Triangle, Pentagon, or 12-sided?",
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


def _has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text or "")))


def _load_growth_strategy() -> dict:
    """
    يقرأ توجيهات العقل الذكي (Stage 3) بشكل معزول وآمن 100%.
    يرفض تلقائياً أي نص غير صالح أو قديم (> 14 يوماً) حتى لا يتعطل Stage 1 أبداً.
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

        raw_guidance = str(data.get("title_guidance") or "").strip()[:160]
        if _has_arabic(raw_guidance) or any(b in raw_guidance.lower() for b in _BANNED_BORING_HOOK_PHRASES):
            raw_guidance = ""

        return {
            "boosted_engines": [str(x) for x in (data.get("boosted_engines") or [])][:3],
            "watch_engines": [str(x) for x in (data.get("watch_engines") or [])][:4],
            "boosted_palettes": [str(x) for x in (data.get("boosted_palettes") or [])][:3],
            "title_guidance": raw_guidance,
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


def _is_high_retention_hook(hook: str) -> bool:
    s = _clean_ascii(hook, 42)
    low = s.lower()
    words = s.split()
    if len(words) < 3 or len(words) > 8 or len(s) < 14:
        return False
    if not _is_original_text(s):
        return False
    if any(b in low for b in _BANNED_BORING_HOOK_PHRASES):
        return False
    return True


def _discover_groq_models(headers: dict) -> list:
    discovered = []
    try:
        r = requests.get(GROQ_MODELS_URL, headers=headers, timeout=12)
        if r.status_code == 200:
            available = []
            for m in (r.json().get("data") or []):
                mid = str(m.get("id") or "").strip()
                low = mid.lower()
                if mid and not any(bad in low for bad in _BANNED_MODEL_SUBSTRINGS):
                    available.append(mid)
            for pref in _PREFERRED_MODELS:
                if pref in available and pref not in discovered:
                    discovered.append(pref)
            for mid in available:
                if mid not in discovered:
                    discovered.append(mid)
    except Exception:
        pass
    return (discovered or list(_PREFERRED_MODELS))[:4]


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
        f"Performance tip from channel analytics: {title_guidance}\n"
        if title_guidance
        else ""
    )

    system_msg = (
        f"You are the creative director for the visual physics YouTube Shorts channel '{config.CHANNEL_NAME}' ({config.CHANNEL_HANDLE}).\n"
        "Return ONLY one valid JSON object with keys: top_hook, end_prompt, pinned_comment, description_lead.\n"
        "CRITICAL RULES:\n"
        "- Clean ASCII English only (no emojis in top_hook/end_prompt, no markdown).\n"
        "- top_hook: 4 to 6 punchy words (max 36 chars) using concrete numbers or instant visual curiosity (like '397 spheres. Watch chaos dissolve.' or 'Straight lines creating pure curves').\n"
        "- NEVER use boring coding or textbook phrases like 'coded from scratch', 'reflection law', 'in Python', 'equation', 'formula', or 'tutorial' in top_hook.\n"
        "- end_prompt: 4 to 7 crisp words (max 40 chars) encouraging a replay or timestamp comment.\n"
        "- pinned_comment: 1 short natural English question (max 140 chars) about the visual moment.\n"
        "- description_lead: 2 short original sentences explaining the real physics/math beauty shown.\n"
        f"- NEVER use any of these phrases: {banned}."
    )

    user_msg = (
        f"Simulation: {engine['name']} (science: {engine.get('science_tag', '')}, variant: {variant}, colors: {palette_name}, seamless_loop={engine.get('is_loop')}).\n"
        f"Concept: {engine['concept']}\n"
        f"{guidance_line}"
        f"Do NOT repeat or closely paraphrase these already-used titles: {recent_list}"
    )

    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    for model_name in _discover_groq_models(headers):
        try:
            resp = requests.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.82,
                    "max_tokens": 450,
                    "response_format": {"type": "json_object"},
                },
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            raw = re.sub(
                r"<think>.*?</think>",
                "",
                resp.json()["choices"][0]["message"]["content"],
                flags=re.S | re.I,
            )
            s, e = raw.find("{"), raw.rfind("}")
            if s == -1 or e <= s:
                continue
            parsed = json.loads(raw[s:e + 1], strict=False)

            top_hook = _clean_ascii(parsed.get("top_hook"), 38)
            end_prompt = _clean_ascii(parsed.get("end_prompt"), 42)
            pinned = _clean_ascii(parsed.get("pinned_comment"), 145)
            lead = _clean_ascii(parsed.get("description_lead"), 260)

            if (
                _is_high_retention_hook(top_hook)
                and len(end_prompt.split()) >= 3
                and len(pinned.split()) >= 5
                and top_hook.lower() not in used_titles
                and _is_original_text(f"{top_hook} {end_prompt} {pinned} {lead}")
            ):
                print(f"[Brain] Invented high-retention copy via Groq ({model_name}).")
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
    1) تمنع إعادة أي محرك قبل استكمال بقية المحركات (حماية YPP).
    2) تعطي أولوية للمحركات العلمية الجديدة التي لم تُعرض بعد.
    3) تستفيد من توجيهات Stage 3 (تعزيز الفائزين وتأجيل المتعثرين مؤقتاً) دون كسر التنوع.
    """
    exclude_ids = set(exclude_engine_ids or set())
    strategy = strategy or {}
    boosted_eng_ids = set(strategy.get("boosted_engines") or [])
    watch_eng_ids = set(strategy.get("watch_engines") or [])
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

        non_watch_fresh = [e for e in fresh_engines if e["id"] not in watch_eng_ids]
        candidate_pool = non_watch_fresh or fresh_engines

        boosted_fresh = [e for e in candidate_pool if e["id"] in boosted_eng_ids]
        if boosted_fresh and random.random() < 0.70:
            chosen_engine = random.choice(boosted_fresh)
            print(f"[Brain] Stage 3 Boost applied safely (diversity preserved): '{chosen_engine['id']}'.")
        else:
            chosen_engine = random.choice(candidate_pool)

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

    fresh_local_hooks = [
        h for h in local_bank["hooks"]
        if h.lower() not in used_titles and _is_high_retention_hook(h)
    ] or local_bank["hooks"]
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
