import datetime
import json
import os
import random
import re
import config
import engine_facts
import llm_router
import niche_guard

STRATEGY_FILE = config.STRATEGY_FILE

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
    "phase snaps",
)

_PRIORITY_NEW_ENGINES = [
    "optical_caustics_chamber",
    "ellipse_focal_convergence",
    "chaos_butterfly_pendulums",
    "growth_resonance_arena",
]

# بنك عناوين أرقام وفضول بصري مضبوط بالأرقام الفعلية لكل محرك
_LOCAL_CREATIVE_COPY = {
    "optical_caustics_chamber": {
        "hooks": [
            "1,000 rays trapped in one mirror",
            "Watch 1,000 beams carve pure light",
            "1 ray turns into 1,000 glowing arcs",
            "Trapping 1,000 light beams in glass",
        ],
        "end_prompts": [
            "Did you expect that light shape?",
            "Try 2,500 rays next? Subscribe!",
            "Which bounce looked sharpest?",
        ],
        "comments": [
            "Notice how 1,000 straight rays naturally curve into a razor-sharp shape of light! Should we test 2,500 rays next?",
            "Watch the glow sharpen as the ray count climbs — which mirror shape should CortexLab test next?",
        ],
    },
    "ellipse_focal_convergence": {
        "hooks": [
            "{n} orbs hit the exact same spot",
            "Every bounce meets one tiny target",
            "{n} paths. One impossible collision.",
            "Watch {n} orbs lock onto one dot",
        ],
        "end_prompts": [
            "Notice they hit at the exact instant?",
            "Should we launch 500 orbs next?",
            "{n} paths. Zero missed targets.",
        ],
        "comments": [
            "Every orb fires in a different direction, yet all {n} collide at the exact same instant! Did you spot the second focus?",
            "Each bounce plays a live note before all {n} orbs meet at one point. Try 500 orbs next?",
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
            "Part 2: 120 pendulums? Follow!",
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
            "9 rotating neon layers deep dive",
            "Wait for the full fractal reveal",
            "9 layers ringing crystal notes",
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
            "{n} orbs hit one curved mirror",
            "Charging the portal to 100% nonstop",
            "{n} shots. Zero missed targets.",
            "Wait until all {n} charge the portal",
        ],
        "end_prompts": [
            "Did you catch how the mirror aims?",
            "Next portal test: 150 orbs? Subscribe!",
        ],
        "comments": [
            "Notice how the mirror curve steers all {n} falling orbs right into the portal! Should we try 150 orbs next?",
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
            "14 paths weave a blooming star",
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


def _load_growth_strategy() -> dict:
    """Safely load Stage 3 strategy guidance (including best_hour_utc), ignoring stale (>14d) data."""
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
        if (
            llm_router.has_arabic(raw_guidance)
            or llm_router.has_cjk(raw_guidance)
            or any(b in raw_guidance.lower() for b in _BANNED_BORING_HOOK_PHRASES)
        ):
            raw_guidance = ""

        best_hour = data.get("best_hour_utc")
        try:
            best_hour = int(best_hour) if best_hour is not None else None
            if best_hour is not None and not (0 <= best_hour <= 23):
                best_hour = None
        except Exception:
            best_hour = None

        return {
            "boosted_engines": [str(x) for x in (data.get("boosted_engines") or [])][:3],
            "watch_engines": [str(x) for x in (data.get("watch_engines") or [])][:4],
            "boosted_palettes": [str(x) for x in (data.get("boosted_palettes") or [])][:3],
            "best_hour_utc": best_hour,
            "title_guidance": raw_guidance,
        }
    except Exception:
        return {}


def record_episode_history(episode: dict, filename: str):
    history = load_history()
    history.append({
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "filename": filename,
        "mode": episode.get("mode", "original_generative_physics_v2"),
        "series_number": episode.get("series_number"),
        "engine_id": episode.get("engine_id", ""),
        "variant": episode.get("variant", ""),
        "palette_id": episode.get("palette_id", ""),
        "instrument": episode.get("instrument", ""),
        "scale_id": episode.get("scale_id", ""),
        "combo_key": episode.get("combo_key", ""),
        "title": episode.get("title", ""),
        "ai_source": episode.get("ai_source", "local_fallback"),
        "optimal_publish_utc": episode.get("optimal_publish_utc", ""),
        "source_platform": "cortexlab_procedural_engine_v2",
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-300:], f, indent=2, ensure_ascii=False)


def _compute_next_optimal_publish_utc(history: list, best_hour_utc=None) -> str:
    """Schedule using Stage 3 best_hour_utc first, falling back to configured slots without stacking."""
    now = datetime.datetime.now(datetime.timezone.utc)
    used_dates = {
        str(h.get("optimal_publish_utc") or "")[:10]
        for h in history[-20:]
        if h.get("optimal_publish_utc")
    }
    used_slots = {str(h.get("optimal_publish_utc") or "") for h in history[-20:]}

    slots = list(config.SCHEDULE_SLOTS_UTC) or ["18:00", "14:00", "22:00"]
    if best_hour_utc is not None:
        preferred_slot = f"{int(best_hour_utc):02d}:00"
        slots = [preferred_slot] + [s for s in slots if s != preferred_slot]

    # Prefer strictly 1 Short per UTC calendar day at the winning hour
    for day_offset in range(0, 10):
        day = (now + datetime.timedelta(days=day_offset)).date()
        day_str = day.strftime("%Y-%m-%d")
        if day_str in used_dates:
            continue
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

    return (now + datetime.timedelta(hours=24)).strftime("%Y-%m-%dT18:00:00Z")


def _is_original_text(text: str) -> bool:
    low = str(text or "").lower()
    banned = [p.lower() for p in config.SPEC.get("banned_reference_phrases", [])]
    return not any(b in low for b in banned)


def _is_duplicate_title(candidate: str, used_titles: list, threshold: float = 0.60) -> bool:
    cand_norm = llm_router.normalize_for_dedup(candidate)
    if not cand_norm:
        return True
    for old in used_titles:
        if llm_router.normalize_for_dedup(old) == cand_norm:
            return True
        if llm_router.jaccard_similarity(candidate, old) >= threshold:
            return True
    return False


def _is_high_retention_hook(hook: str) -> bool:
    s = llm_router.clean_ascii(hook, 42)
    low = s.lower()
    words = s.split()
    if len(words) < 3 or len(words) > 8 or len(s) < 14:
        return False
    if llm_router.has_cjk(s) or llm_router.has_arabic(s):
        return False
    if not _is_original_text(s):
        return False
    if any(b in low for b in _BANNED_BORING_HOOK_PHRASES):
        return False
    return True


def _invent_copy_with_router(
    engine: dict,
    variant: str,
    palette_name: str,
    facts: dict,
    used_titles: list,
    title_guidance: str = "",
) -> tuple:
    banned = config.SPEC.get("banned_reference_phrases", [])
    recent_list = used_titles[-15:]
    guidance_line = (
        f"Performance tip from channel analytics: {title_guidance}\n"
        if title_guidance
        else ""
    )

    system_msg = (
        f"You are the creative director for the visual physics YouTube Shorts channel '{config.CHANNEL_NAME}' ({config.CHANNEL_HANDLE}).\n"
        "Return ONLY one valid JSON object with keys: top_hook, end_prompt, pinned_comment, description_lead.\n"
        "CRITICAL RULES:\n"
        "- Clean ASCII English only (no emojis in top_hook/end_prompt, no markdown, no CJK).\n"
        "- Use ONLY the EXACT numerical facts provided below. NEVER invent different orb/ray/sphere counts.\n"
        "- top_hook: 4 to 6 punchy words (max 38 chars) using the real number and instant visual curiosity.\n"
        "- NEVER use boring phrases like 'coded from scratch', 'reflection law', 'in Python', 'equation', 'formula', 'tutorial', or 'phase snaps'.\n"
        "- end_prompt: 4 to 7 crisp words (max 42 chars) encouraging replay, timestamp comment, or following the series.\n"
        "- pinned_comment: 1 short natural English question (max 140 chars) about the visual moment.\n"
        "- description_lead: 2 crisp original sentences explaining the real physics/math beauty shown.\n"
        f"- NEVER use any of these phrases: {banned}."
    )

    user_msg = (
        f"Simulation: {engine['name']} (science: {engine.get('science_tag', '')}, variant: {variant}, "
        f"colors: {palette_name}, seamless_loop={engine.get('is_loop')}).\n"
        f"EXACT VERIFIED FACTS (must match!): {facts['summary']}\n"
        f"Physics insight: {facts['physics_explainer']}\n"
        f"{guidance_line}"
        f"Do NOT repeat or closely paraphrase these already-used titles: {recent_list}"
    )

    def _validate(parsed: dict) -> tuple:
        top_hook = llm_router.clean_ascii(parsed.get("top_hook"), 38)
        end_prompt = llm_router.clean_ascii(parsed.get("end_prompt"), 42)
        pinned = llm_router.clean_ascii(parsed.get("pinned_comment"), 145)
        lead = llm_router.clean_ascii(parsed.get("description_lead"), 260)

        if not _is_high_retention_hook(top_hook):
            return False, "top_hook failed retention/style check"
        if _is_duplicate_title(top_hook, used_titles):
            return False, f"top_hook too similar to existing title ({top_hook})"
        if len(end_prompt.split()) < 3 or len(pinned.split()) < 5 or len(lead.split()) < 6:
            return False, "copy field too short"
        if not _is_original_text(f"{top_hook} {end_prompt} {pinned} {lead}"):
            return False, "banned reference phrase detected"
        return True, "ok"

    parsed, source = llm_router.call_json_llm(
        system_msg=system_msg,
        user_msg=user_msg,
        task="creative_en",
        temperature=0.78,
        max_tokens=450,
        timeout=22,
        validator=_validate,
    )
    if not parsed:
        return {}, "local_fallback"

    return {
        "top_hook": llm_router.clean_ascii(parsed.get("top_hook"), 38),
        "end_prompt": llm_router.clean_ascii(parsed.get("end_prompt"), 42),
        "pinned_comment": llm_router.clean_ascii(parsed.get("pinned_comment"), 145),
        "description_lead": llm_router.clean_ascii(parsed.get("description_lead"), 260),
    }, source


def _pick_fresh_combo(history: list, exclude_engine_ids: set = None, strategy: dict = None) -> tuple:
    """Anti-repetition memory v3: prevents engine+palette fatigue and applies Stage 3 guidance safely."""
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
            print(f"[Brain] Stage 3 Boost applied safely: '{chosen_engine['id']}'.")
        else:
            chosen_engine = random.choice(candidate_pool)

    # Strong pattern-fatigue guard: avoid repeating same (engine_id, palette_id) in last 10 videos
    recent_engine_pal = {
        (str(h.get("engine_id") or ""), str(h.get("palette_id") or ""))
        for h in history[-10:]
    }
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
            if (chosen_engine["id"], p["id"]) in recent_engine_pal:
                continue
            key = f"{chosen_engine['id']}|{v}|{p['id']}"
            if key not in seen_combos:
                fresh_pairs.append((v, p))

    if not fresh_pairs:
        for v in all_vars:
            for p in palettes:
                if (chosen_engine["id"], p["id"]) in recent_engine_pal:
                    continue
                key = f"{chosen_engine['id']}|{v}|{p['id']}"
                if key not in seen_combos:
                    fresh_pairs.append((v, p))

    if not fresh_pairs:
        for v in all_vars:
            for p in palettes:
                fresh_pairs.append((v, p))

    boosted_pairs = [vp for vp in fresh_pairs if vp[1]["id"] in boosted_pal_ids]
    if boosted_pairs and random.random() < 0.60:
        chosen_variant, chosen_palette = random.choice(boosted_pairs)
    else:
        chosen_variant, chosen_palette = random.choice(fresh_pairs)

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

    facts = engine_facts.get_engine_facts(engine["id"], variant)
    primary_n = facts.get("primary_number", "")
    series_num = len(history) + 1
    playlist_title = engine_facts.get_playlist_title(engine["id"])
    topic_tags = engine_facts.get_hashtags(engine["id"], limit=5)

    seed = random.randint(10000, 999999)
    rng = random.Random(seed)
    used_titles = [str(h.get("title") or "").strip() for h in history if h.get("title")]

    ai_copy, ai_source = _invent_copy_with_router(
        engine=engine,
        variant=variant,
        palette_name=palette["name"],
        facts=facts,
        used_titles=used_titles,
        title_guidance=strategy.get("title_guidance", ""),
    )

    local_bank = _LOCAL_CREATIVE_COPY.get(engine["id"], _LOCAL_CREATIVE_COPY["harmonic_hex_prism"])
    rendered_hooks = [h.format(n=primary_n) for h in local_bank["hooks"]]
    rendered_ends = [e.format(n=primary_n) for e in local_bank["end_prompts"]]
    rendered_comments = [c.format(n=primary_n) for c in local_bank["comments"]]

    fresh_local_hooks = [
        h for h in rendered_hooks
        if not _is_duplicate_title(h, used_titles) and _is_high_retention_hook(h)
    ] or rendered_hooks

    top_hook = ai_copy.get("top_hook") or rng.choice(fresh_local_hooks)
    end_prompt = ai_copy.get("end_prompt") or rng.choice(rendered_ends)
    pinned_comment = ai_copy.get("pinned_comment") or rng.choice(rendered_comments)
    desc_lead = ai_copy.get("description_lead") or facts["summary"]

    scale_choice = rng.choice([
        "c_major_pent",
        "d_major_pent",
        "f_lydian_pent",
        "a_minor_pent",
        "g_major_pent",
        "e_minor_pent",
    ])
    optimal_utc = _compute_next_optimal_publish_utc(
        history,
        best_hour_utc=strategy.get("best_hour_utc"),
    )
    combo_key = f"{engine['id']}|{variant}|{palette['id']}"

    science_tag = str(engine.get("science_tag") or "GENERATIVE PHYSICS LAB")
    science_emoji = engine_facts.get_science_emoji(engine["id"])
    yt_title = engine_facts.format_yt_title(top_hook, engine["id"], max_len=62)
    yt_comment = (
        pinned_comment if pinned_comment.startswith(science_emoji) else f"{science_emoji} {pinned_comment}"
    )[:180]
    tag_line = " ".join(topic_tags)
    description = (
        f"{science_emoji} Physics Sim #{series_num} — {playlist_title}\n\n"
        f"{desc_lead}\n\n"
        f"Why it happens: {facts['physics_explainer']}\n"
        f"Lab Concept: {engine['name']} ({science_tag})\n\n"
        f"{yt_comment}\n\n"
        f"{config.CHANNEL_HANDLE}\n{tag_line}"
    )

    tags_clean = [t.lstrip("#") for t in topic_tags if t.lower() != "#shorts"]
    niche_ok, niche_reason = niche_guard.validate_episode_niche_lock(
        engine_id=engine["id"],
        title=yt_title,
        description=description,
        category_id=config.CHANNEL_CATEGORY_ID,
        tags=tags_clean,
    )
    if not niche_ok:
        raise ValueError(f"Niche-lock blocked episode '{engine['id']}': {niche_reason}")

    episode = {
        "mode": "original_generative_physics_v2",
        "series_number": series_num,
        "playlist_title": playlist_title,
        "ai_source": ai_source,
        "science_emoji": science_emoji,
        "engine_id": engine["id"],
        "engine_name": engine["name"],
        "science_tag": science_tag,
        "variant": variant,
        "combo_key": combo_key,
        "engine_facts": facts,
        "duration_sec": float(engine["duration_sec"]),
        "instrument": instrument,
        "scale_id": scale_choice,
        "is_loop": bool(engine.get("is_loop", False)),
        "palette_id": palette["id"],
        "palette": palette,
        "title": yt_title,
        "top_hook": top_hook,
        "end_prompt": end_prompt,
        "description": description,
        "pinned_comment": yt_comment,
        "tags": tags_clean,
        "optimal_publish_utc": optimal_utc,
        "recommended_slots_utc": list(config.SCHEDULE_SLOTS_UTC),
        "seed": seed,
        "topic_fingerprint": f"{engine['id']}_{variant}_{palette['id']}_{scale_choice}_{seed}",
        "brain_qa_score": 10,
        "brain_qa_notes": f"100% original CortexLab scientific simulation ({combo_key}, facts={facts['primary_number']} {facts['primary_unit']})",
    }

    print(
        f"[Gate 1] APPROVED Sim #{series_num} | AI={ai_source} | Engine='{episode['engine_id']}' ({variant}) | "
        f"Palette='{palette['id']}' | Facts='{primary_n} {facts['primary_unit']}' | "
        f"Title='{yt_title}' | PeakUTC='{optimal_utc}'"
    )
    return episode
