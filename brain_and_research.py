import json
import random
import re
import subprocess
import requests
import config

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]


def fetch_trending_inspiration() -> str:
    """يبحث بسرعة في الترند الأمريكي عبر yt-dlp لاستخلاص أفكار الهوك."""
    query = random.choice(config.TREND_QUERIES)
    try:
        cmd = [
            "yt-dlp", "--flat-playlist", "--dump-json",
            f"ytsearch5:{query}"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        titles = []
        for line in res.stdout.strip().splitlines():
            try:
                data = json.loads(line)
                if "title" in data:
                    titles.append(data["title"])
            except json.JSONDecodeError:
                continue
        if titles:
            return " | ".join(titles[:5])
    except Exception as e:
        print(f"[Research] Fallback to default trends ({e})")
    return "Cat hates Monday morning meeting | Dog checks bank account after buying treats | Cat manager micromanaging"


def _extract_json(raw_text: str) -> dict:
    """يستخرج كائن JSON بأمان حتى لو أضاف النموذج وسوم تفكير أو علامات تنسيق."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No valid JSON object found in response: {cleaned[:150]}")
    return json.loads(cleaned[start:end + 1])


def _discover_groq_models() -> list:
    """يجلب النماذج النصية النشطة حالياً من حسابك في Groq تلقائياً كاحتياط ضد 404."""
    try:
        resp = requests.get(
            f"{GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        models = []
        excluded = ("whisper", "tts", "guard", "embed", "audio", "orpheus", "playai")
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
        "temperature": 0.85,
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=50)
    # بعض النماذج المفتوحة لا تقبل response_format فتُرجع 400؛ نعيد الطلب بدونها تلقائياً
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp = requests.post(url, headers=headers, json=payload, timeout=50)

    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:220]}")

    content = resp.json()["choices"][0]["message"]["content"]
    return _extract_json(content)


def _call_llm(system_prompt: str, user_prompt: str) -> dict:
    """العقل الذكي: يجرب نماذج Groq المفتوحة، يكتشف البدائل تلقائياً، ثم ينتقل لـ OpenRouter إن وجد."""
    if config.GROQ_API_KEY:
        tried = set()
        candidates = list(GROQ_PREFERRED_MODELS)

        # تجربة النماذج المفضلة أولاً
        for model in candidates:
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

        # اكتشاف تلقائي لأي نموذج نشط في حساب Groq إذا فشلت الأسماء المفضلة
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

    # البديل الاحتياطي الاختياري: OpenRouter Free Router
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

    raise RuntimeError("All LLM providers failed. Verify GROQ_API_KEY in GitHub Secrets.")


def _validate_episode(data: dict) -> bool:
    if not isinstance(data, dict):
        return False
    for key in ("title", "description", "pinned_comment", "scenes"):
        if key not in data or not data[key]:
            return False
    scenes = data["scenes"]
    if not isinstance(scenes, list) or len(scenes) < 4:
        return False
    for sc in scenes:
        if not isinstance(sc, dict):
            return False
        if not sc.get("narration", "").strip() or not sc.get("image_prompt", "").strip():
            return False
    return True


def generate_episode(video_index: int) -> dict:
    """يولد سيناريو كوميدي عائلي أصلي + مشاهد متناسقة + SEO + تعليق أول تفاعلي."""
    trends = fetch_trending_inspiration()

    system_prompt = """You are a viral US YouTube Shorts comedy writer for the channel 'Corporate Paws'.
You write 22-35 second hilarious, relatable stories about a realistic cat or dog dealing with human adulting (rent, corporate meetings, Monday mornings, coffee addiction, checking bank accounts).

STRICT RULES:
1. STRICTLY FAMILY-FRIENDLY (G-RATED): Zero NSFW, zero adult themes, zero profanity, zero violence. Safe for all ages.
2. Start with an instant, punchy 3-second HOOK (no intros like 'Hey guys').
3. Keep sentences short, witty, and natural American English.
4. End with a seamless LOOP sentence that connects back to the opening hook.
5. Create exactly 6 visual scenes. EVERY scene prompt MUST describe the EXACT SAME fully clothed animal character (e.g., 'a stressed orange tabby cat wearing a wrinkled white dress shirt and loose red tie') in photorealistic 8k cinematic photography, vertical 9:16 framing, expressive face, NO text in image.
6. Return ONLY valid JSON matching this exact schema:
{
  "title": "Catchy US Shorts title under 55 chars with 1 emoji",
  "description": "2 short funny lines + 5 relevant hashtags including #shorts #funnycats #corporatepaws",
  "pinned_comment": "A funny engagement-bait question from the pet's POV to spark replies",
  "scenes": [
    {
      "narration": "Short punchy spoken line for this scene (10-16 words)",
      "image_prompt": "Detailed photorealistic prompt of the same character doing the action, cinematic lighting, 9:16 vertical, no text"
    }
  ]
}"""

    user_prompt = (
        f"Create Episode #{video_index} inspired by current US pet comedy vibes: {trends}. "
        f"Make it completely clean, genuinely funny, relatable to tired US office workers, and visually expressive."
    )

    for attempt in range(2):
        data = _call_llm(system_prompt, user_prompt)
        if _validate_episode(data):
            return data
        print(f"[Brain] Episode schema incomplete (attempt {attempt + 1}), retrying...")

    raise ValueError("LLM failed to return a valid episode structure after retries.")
