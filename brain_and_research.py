import datetime
import json
import os
import random
import re
import time
import requests
import config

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
        "mode": episode.get("mode", "kinetic_optical_illusion"),
        "illusion_id": episode.get("illusion_id", ""),
        "palette_id": episode.get("palette_id", ""),
        "title": episode.get("title", ""),
        "source_platform": "procedural_3d_engine",
        "topic_fingerprint": episode.get("topic_fingerprint", ""),
    })
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-150:], f, indent=2, ensure_ascii=False)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object in LLM response.")
    return json.loads(txt[s:e + 1])


def _parse_retry_wait_sec(err_text: str, headers: dict) -> float:
    ra = headers.get("retry-after") or headers.get("Retry-After")
    if ra:
        try:
            return max(1.0, min(15.0, float(ra)))
        except ValueError:
            pass
    m = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", err_text or "", re.IGNORECASE)
    if m:
        return max(1.0, min(15.0, float(m.group(1))))
    return 5.0


def _call_cloudflare_text_json(messages: list, temperature: float = 0.65) -> dict:
    if not (config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID):
        return {}

    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    for model_id in config.CLOUDFLARE_TEXT_MODELS:
        url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"
        try:
            resp = requests.post(
                url,
                headers=headers,
                json={"messages": messages, "temperature": temperature, "max_tokens": 750},
                timeout=45,
            )
            if resp.status_code == 200:
                res_obj = resp.json().get("result") or {}
                txt = res_obj.get("response") if isinstance(res_obj, dict) else str(res_obj)
                if txt:
                    print(f"[Brain] Script generated via Cloudflare ({model_id}).")
                    return _extract_json_object(str(txt))
            print(f"[Brain / CF] {model_id} HTTP {resp.status_code}: {resp.text[:110]}")
        except Exception as e:
            print(f"[Brain / CF] {model_id} error: {str(e)[:100]}")
    return {}


def _call_llm_json(messages: list, temperature: float = 0.65) -> dict:
    last_err = "No LLM credentials configured."

    if config.GROQ_API_KEY:
        headers = {
            "Authorization": f"Bearer {config.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        for round_idx in range(2):
            saw_429 = False
            shortest_wait = 8.0

            for model_name in config.GROQ_TEXT_MODELS:
                for use_json_mode in (True, False):
                    payload = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temperature,
                    }
                    if use_json_mode:
                        payload["response_format"] = {"type": "json_object"}
                    try:
                        resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=45)
                        if resp.status_code == 200:
                            content = resp.json()["choices"][0]["message"]["content"]
                            parsed = _extract_json_object(content)
                            print(f"[Brain] Script generated cleanly via Groq ({model_name}).")
                            return parsed

                        err_body = resp.text[:160]
                        last_err = f"{model_name} HTTP {resp.status_code}: {err_body}"
                        if resp.status_code == 429:
                            saw_429 = True
                            shortest_wait = min(shortest_wait, _parse_retry_wait_sec(err_body, resp.headers))
                            print(f"[Brain] Rate limit (429) on {model_name}; switching model...")
                            break
                        if resp.status_code == 400 and use_json_mode:
                            continue
                        break
                    except Exception as e:
                        last_err = f"{model_name} error: {str(e)[:100]}"
                        break

            if saw_429 and round_idx == 0:
                wait_s = min(12.0, max(2.5, shortest_wait + 1.0))
                print(f"[Brain] Groq busy (429). Waiting {wait_s:.1f}s before retry...")
                time.sleep(wait_s)
            else:
                break

    cf_res = _call_cloudflare_text_json(messages, temperature=temperature)
    if cf_res:
        return cf_res

    raise RuntimeError(f"All LLM providers failed. Last error: {last_err}")


def _clean_ascii(text: str) -> str:
    txt = str(text or "")
    replacements = {
        "\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2014": ", ", "\u2013": ", ", "\u2026": "...",
    }
    for bad, good in replacements.items():
        txt = txt.replace(bad, good)
    txt = re.sub(r"\[[^\]]*\]", " ", txt)
    txt = re.sub(r"\*[^\*]*\*", " ", txt)
    txt = re.sub(r"[^\x20-\x7E]", " ", txt)
    txt = re.sub(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+([.,!?])", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _pick_next_illusion_and_palette(history: list) -> tuple:
    illusions = list(config.SPEC["illusions"])
    palettes = list(config.SPEC["palettes"])

    recent_illusions = [str(h.get("illusion_id") or "") for h in history[-len(illusions) + 1:] if h.get("illusion_id")]
    fresh_illusions = [ill for ill in illusions if ill["id"] not in recent_illusions]
    if not fresh_illusions:
        last_ill = str(history[-1].get("illusion_id") or "") if history else ""
        fresh_illusions = [ill for ill in illusions if ill["id"] != last_ill] or illusions
    chosen_illusion = random.choice(fresh_illusions)

    recent_palettes = [str(h.get("palette_id") or "") for h in history[-3:] if h.get("palette_id")]
    fresh_palettes = [p for p in palettes if p["id"] not in recent_palettes] or palettes
    chosen_palette = random.choice(fresh_palettes)

    return chosen_illusion, chosen_palette


def _gate1_validate_script(draft: dict, illusion: dict) -> tuple:
    rules = config.SPEC.get("script_rules", {})
    min_w = int(rules.get("min_words", 45))
    max_w = int(rules.get("max_words", 62))
    banned_cliches = [c.lower() for c in rules.get("banned_cliches", [])]
    banned_unsafe = [u.lower() for u in rules.get("banned_unsafe_words", [])]

    narration = _clean_ascii(draft.get("narration", ""))
    words = narration.split()
    wc = len(words)
    if not (min_w <= wc <= max_w):
        return False, f"Narration length ({wc} words) must be between {min_w} and {max_w} words.", None

    if any(len(re.sub(r"[^a-zA-Z]", "", w)) > 16 for w in words):
        return False, "Contains an overly long word (>16 letters). Use crisp everyday words.", None

    title = _clean_ascii(draft.get("title") or illusion["default_headline"])[:56]
    hook_tag = _clean_ascii(draft.get("hook_tag") or illusion["hook_tag"]).upper()[:22]
    top_headline = _clean_ascii(draft.get("top_headline") or illusion["default_headline"]).upper()
    focus_hint = _clean_ascii(draft.get("focus_hint") or illusion["default_hint"]).upper()[:36]
    pinned_comment = _clean_ascii(draft.get("pinned_comment") or "LEFT or RIGHT first? Comment one word!")

    hl_words = top_headline.split()
    if len(hl_words) > 6 or len(top_headline) > 36:
        top_headline = illusion["default_headline"].upper()
    if len(top_headline.split()) < 3:
        top_headline = illusion["default_headline"].upper()

    combined_low = " ".join([title, hook_tag, top_headline, narration, pinned_comment]).lower()
    for bad in banned_unsafe:
        if re.search(rf"\b{re.escape(bad)}\b", combined_low):
            return False, f"Unsafe/policy-risk word detected: '{bad}'. Keep content 100% advertiser-safe.", None
    for cliche in banned_cliches:
        if cliche in combined_low:
            return False, f"Banned cliché detected: '{cliche}'. Write direct, captivating English.", None

    if "?" not in narration:
        return False, "Narration must include an interactive question to drive viewer comments.", None

    # التحقق من أن الخاتمة تحتوي سؤالاً ثنائياً سريعاً بإجابة كلمة واحدة (مثل or)
    tail_text = " ".join(words[-14:]).lower()
    if " or " not in tail_text:
        return False, "Final sentence must ask a crisp binary one-word choice question using 'or' (e.g. 'LEFT or RIGHT', 'YES or NO').", None

    desc = str(draft.get("description") or "").strip()
    if not desc:
        desc = f"{title} #shorts #opticalillusion #braintricks #science"
    if "#shorts" not in desc.lower():
        desc += " #shorts"
    if "#opticalillusion" not in desc.lower():
        desc += " #opticalillusion"

    return True, "OK", {
        "title": title,
        "hook_tag": hook_tag,
        "top_headline": top_headline,
        "focus_hint": focus_hint,
        "narration": narration,
        "description": desc,
        "pinned_comment": pinned_comment,
        "word_count": wc,
    }


def create_audited_episode() -> dict:
    history = load_history()
    illusion, palette = _pick_next_illusion_and_palette(history)
    recent_titles = [str(h.get("title") or "") for h in history[-10:] if h.get("title")]
    rules = config.SPEC.get("script_rules", {})

    print(
        f"[Brain] Selected Engine: '{illusion['id']}' ({illusion['name']}) | "
        f"Palette: '{palette['id']}'"
    )

    fix_note = ""
    for attempt in range(1, 4):
        system_prompt = (
            "You are an elite viral YouTube Shorts writer for CortexLab, specializing in interactive 3D kinetic "
            "optical illusions and neuroscience perception challenges (high retention + 100% YouTube monetization-safe).\n\n"
            "STRICT CONSTITUTION RULES:\n"
            f"1. Total narration length: {rules.get('ideal_words_range', '48 to 58 words')} (4 crisp, natural sentences).\n"
            "2. Sentence 1 (0-3s): Instant personal brain challenge hook ('Can your mind reverse this spin right now?').\n"
            "3. Sentence 2: Direct interactive eye instruction mentioning the RED CENTER DOT (e.g. 'Lock onto the red dot, blink once, and command it to flip.').\n"
            "4. Sentence 3: ONE genuinely fascinating, crystal-clear neuroscience fact explaining WHY their brain flips the image "
            "(everyday English, NO clunky jargon, NO medical claims).\n"
            "5. Sentence 4 (CRITICAL FOR COMMENTS): End with a punchy, instant ONE-WORD binary choice question using 'or' "
            "(e.g. 'Did it spin left or right first? Drop one word below.' or 'Did it flip for you, yes or no?'). "
            "NEVER ask vague or long-answer questions.\n"
            "6. 'top_headline': Bold 4 to 6 word scroll-stopping challenge (max 34 chars), like 'REVERSE THIS SPIN WITH YOUR MIND' "
            "or 'LEFT OR RIGHT? YOU DECIDE'. Never use generic filler headlines.\n"
            "7. Natural spoken American English designed for one smooth, hypnotic continuous read. Straight ASCII only. NO emojis in narration or headline.\n"
            "Return ONLY a valid raw JSON object."
        )

        user_prompt = (
            f"ILLUSION ENGINE: {illusion['name']}\n"
            f"REAL NEUROSCIENCE CONCEPT: {illusion['science_concept']}\n"
            f"TARGET HEADLINE ENERGY: {illusion['default_headline']}\n"
            f"REQUIRED ONE-WORD COMMENT CTA: {illusion['comment_cta_angle']}\n"
            f"Recent titles to avoid repeating: {recent_titles[-6:]}\n"
            + (f"FIX THIS ISSUE FROM PREVIOUS DRAFT: {fix_note}\n" if fix_note else "")
            + "\nReturn JSON:\n"
            "{\n"
            '  "title": "Scroll-stopping Shorts title under 52 chars",\n'
            '  "hook_tag": "2-word pill tag (e.g. BRAIN CHALLENGE)",\n'
            '  "top_headline": "4-6 punchy words (max 34 chars, bold challenge)",\n'
            '  "focus_hint": "4-6 word cue mentioning RED DOT",\n'
            '  "narration": "48 to 58 words continuous spoken script ending in a 1-word binary question (left or right / yes or no).",\n'
            '  "description": "1 short curiosity sentence + #shorts #opticalillusion #braintricks #science",\n'
            '  "pinned_comment": "Short 1-word binary question matching the ending (e.g. LEFT or RIGHT first?)"\n'
            "}"
        )

        draft = _call_llm_json(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.68,
        )

        ok, msg, clean = _gate1_validate_script(draft, illusion)
        if not ok:
            fix_note = msg
            print(f"[Gate 1] Retrying script ({attempt}/3): {msg}")
            continue

        seed = random.randint(1000, 999999)
        spin_dir = random.choice([-1.0, 1.0])
        spin_speed = round(random.uniform(1.15, 1.45) * spin_dir, 3)
        tilt_deg = round(random.uniform(12.0, 24.0), 1)

        print(
            f"[Gate 1] APPROVED | Words={clean['word_count']} | "
            f"Headline='{clean['top_headline']}' | Engine={illusion['id']}"
        )

        return {
            "mode": "kinetic_optical_illusion",
            "illusion_id": illusion["id"],
            "illusion_name": illusion["name"],
            "palette_id": palette["id"],
            "palette": palette,
            "title": clean["title"],
            "hook_tag": clean["hook_tag"],
            "top_headline": clean["top_headline"],
            "focus_hint": clean["focus_hint"],
            "narration": clean["narration"],
            "description": clean["description"],
            "pinned_comment": clean["pinned_comment"],
            "topic_fingerprint": f"{illusion['id']}_{palette['id']}_{seed}",
            "spin_speed": spin_speed,
            "tilt_deg": tilt_deg,
            "seed": seed,
            "brain_qa_score": 10,
            "brain_qa_notes": f"Verified against channel_spec.json ({illusion['name']})",
        }

    raise RuntimeError(f"Gate 1 could not approve script after 3 attempts: {fix_note}")
