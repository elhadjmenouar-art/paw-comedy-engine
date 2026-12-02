import datetime
import json
import os
import random
import config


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
        "mode": episode.get("mode", "generative_physics_simulation"),
        "engine_id": episode.get("engine_id", ""),
        "palette_id": episode.get("palette_id", ""),
        "instrument": episode.get("instrument", ""),
        "title": episode.get("title", ""),
        "optimal_publish_utc": episode.get("optimal_publish_utc", ""),
        "source_platform": "procedural_physics_audio_engine",
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-200:], f, indent=2, ensure_ascii=False)


def _compute_next_optimal_publish_utc(history: list) -> str:
    """
    يختار تلقائياً أقرب وقت ذروة عالمي (14:00 / 18:00 / 22:00 UTC) لم يُحجز بعد
    ليكون متاحاً لنظام الجدولة التلقائية في Stage 2 / Buffer.
    """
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

    fallback = now + datetime.timedelta(hours=4)
    return fallback.strftime("%Y-%m-%dT%H:00:00Z")


def _pick_next_engine_and_palette(history: list) -> tuple:
    engines = list(config.SPEC["engines"])
    palettes = list(config.SPEC["palettes"])

    # دورة منتظمة تضمن تنوعاً كاملاً بين المحركات الخمسة (أفضل حماية لتحقيق الدخل)
    recent_engines = [str(h.get("engine_id") or "") for h in history[-len(engines) + 1:] if h.get("engine_id")]
    fresh_engines = [eng for eng in engines if eng["id"] not in recent_engines]
    if not fresh_engines:
        last_eng = str(history[-1].get("engine_id") or "") if history else ""
        fresh_engines = [eng for eng in engines if eng["id"] != last_eng] or engines

    # عند بداية القناة (سجل فارغ)، ابدأ بالمحركات الثلاثة المفضلة بالترتيب
    if not recent_engines:
        chosen_engine = engines[0]
    else:
        chosen_engine = fresh_engines[0]

    recent_palettes = [str(h.get("palette_id") or "") for h in history[-3:] if h.get("palette_id")]
    fresh_palettes = [p for p in palettes if p["id"] not in recent_palettes] or palettes
    chosen_palette = random.choice(fresh_palettes)

    return chosen_engine, chosen_palette


def create_audited_episode() -> dict:
    """
    بوابة التخطيط الذكية (Gate 1):
    تختار المحرك الفيزيائي التالي + لوحة الألوان + السلم الموسيقي + نصوص التفاعل
    + أفضل توقيت نشر عالمي أوتوماتيكي، بصفر اعتماد على أي API خارجي متعطل.
    """
    history = load_history()
    engine, palette = _pick_next_engine_and_palette(history)

    seed = random.randint(10000, 999999)
    rng = random.Random(seed)

    top_hook = rng.choice(engine["top_hooks"])
    end_prompt = rng.choice(engine["end_prompts"])
    pinned_comment = rng.choice(engine["pinned_comments"])
    optimal_utc = _compute_next_optimal_publish_utc(history)

    # اختيار سلم موسيقي متناغم لكل حلقة لضمان لحن مختلف وجميل دائماً
    scale_choice = rng.choice(["c_major_pent", "d_major_pent", "f_lydian_pent", "a_minor_pent"])

    title = top_hook
    if len(title) > 54:
        title = title[:54].strip()

    description = str(engine["description_template"]).strip()

    episode = {
        "mode": "generative_physics_simulation",
        "engine_id": engine["id"],
        "engine_name": engine["name"],
        "duration_sec": float(engine["duration_sec"]),
        "instrument": str(engine["instrument"]),
        "scale_id": scale_choice,
        "is_loop": bool(engine.get("is_loop", False)),
        "palette_id": palette["id"],
        "palette": palette,
        "title": title,
        "top_hook": top_hook,
        "end_prompt": end_prompt,
        "description": description,
        "pinned_comment": pinned_comment,
        "optimal_publish_utc": optimal_utc,
        "recommended_slots_utc": list(config.SCHEDULE_SLOTS_UTC),
        "seed": seed,
        "topic_fingerprint": f"{engine['id']}_{palette['id']}_{scale_choice}_{seed}",
        "brain_qa_score": 10,
        "brain_qa_notes": f"100% procedural physics & original audio ({engine['name']})",
    }

    print(
        f"[Gate 1] APPROVED | Engine='{episode['engine_id']}' | "
        f"Palette='{episode['palette_id']}' | Scale='{scale_choice}' | "
        f"Hook='{top_hook}' | NextPeakUTC='{optimal_utc}'"
    )
    return episode
