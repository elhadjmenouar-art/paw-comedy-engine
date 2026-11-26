import json
import random
import subprocess
import requests
import config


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
            data = json.loads(line)
            if "title" in data:
                titles.append(data["title"])
        if titles:
            return " | ".join(titles[:5])
    except Exception as e:
        print(f"[Research] Fallback to default trends ({e})")
    return "Cat hates Monday morning meeting | Dog checks bank account after buying treats | Cat manager micromanaging"


def _call_llm(system_prompt: str, user_prompt: str) -> dict:
    """العقل المزدوج: يحاول Groq أولاً، وإذا تعذر ينتقل تلقائياً إلى GitHub Models."""
    providers = []

    if config.GROQ_API_KEY:
        providers.append({
            "name": "Groq (Llama-3.3-70B)",
            "url": "https://api.groq.com/openai/v1/chat/completions",
            "key": config.GROQ_API_KEY,
            "model": "llama-3.3-70b-versatile"
        })

    if config.GITHUB_TOKEN:
        providers.append({
            "name": "GitHub Models (Meta-Llama-3.1-70B)",
            "url": "https://models.inference.ai.azure.com/chat/completions",
            "key": config.GITHUB_TOKEN,
            "model": "Meta-Llama-3.1-70B-Instruct"
        })

    if not providers:
        raise RuntimeError("No LLM API key available (Set GROQ_API_KEY or run inside GitHub Actions).")

    for p in providers:
        try:
            print(f"[Brain] Calling {p['name']}...")
            headers = {
                "Authorization": f"Bearer {p['key']}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": p["model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.85,
                "response_format": {"type": "json_object"}
            }
            resp = requests.post(p["url"], headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            content = content.replace("```json", "").replace("```", "").strip()
            return json.loads(content)
        except Exception as e:
            print(f"[Brain] {p['name']} failed: {e}")

    raise RuntimeError("All LLM providers failed.")


def generate_episode(video_index: int) -> dict:
    """يولد سيناريو كامل + وصف مشاهد متناسقة + SEO + تعليق أول تفاعلي."""
    trends = fetch_trending_inspiration()

    system_prompt = """You are a viral US YouTube Shorts comedy writer for the channel 'Corporate Paws'.
You write 22-32 second hilarious, relatable stories about a realistic cat or dog dealing with human adulting (rent, corporate meetings, Monday mornings, coffee addiction, checking bank accounts).

STRICT RULES:
1. Start with an instant, punchy 3-second HOOK (no intros like 'Hey guys').
2. Keep sentences short, witty, and natural American English.
3. End with a seamless LOOP sentence that connects back to the opening hook.
4. Create exactly 6 visual scenes. EVERY scene prompt MUST describe the EXACT SAME animal character (e.g., 'a stressed orange tabby cat wearing a wrinkled white dress shirt and loose red tie') in photorealistic 8k cinematic photography, vertical 9:16 framing, expressive face, NO text in image.
5. Return ONLY valid JSON matching this exact schema:
{
  "title": "Catchy US Shorts title under 55 chars with 1 emoji",
  "description": "2 short funny lines + 5 relevant hashtags including #shorts #funnycats #corporatepaws",
  "pinned_comment": "A funny engagement-bait question from the cat's POV to spark replies",
  "scenes": [
    {
      "narration": "Short punchy spoken line for this scene (10-18 words)",
      "image_prompt": "Detailed photorealistic prompt of the same character doing the action, cinematic lighting, 9:16 vertical, no text"
    }
  ]
}"""

    user_prompt = f"""Create Episode #{video_index} inspired by current US pet comedy vibes: {trends}.
Make it genuinely funny, relatable to tired US office workers, and visually expressive."""

    data = _call_llm(system_prompt, user_prompt)

    # تحقق هيكلي لمنع أي أخطاء في البيانات
    if "scenes" not in data or len(data["scenes"]) < 4:
        raise ValueError("LLM returned invalid scene structure.")
    return data
