"""Multi-provider free-tier LLM router with strict Arabic/English, CJK, and truncation guards.

Routing order defaults:
- analytics_ar / reasoning / reply_en: Gemini Flash -> OpenRouter :free -> NVIDIA NIM -> Groq -> local fallback
- creative_en (short hooks): Gemini Flash-Lite -> Groq -> OpenRouter :free -> NVIDIA NIM -> local fallback
"""

import json
import os
import re
import time
from typing import Callable, Optional, Tuple
import requests

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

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

_GROQ_PREFERRED_MODELS = (
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "moonshotai/kimi-k2-instruct-0905",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
)

# Deprioritized models kept only as last resort (e.g., occasional CJK/Arabic grammar slips)
_GROQ_DEPRIORITIZED_SUBSTRINGS = (
    "qwen3.8-27b",
    "qwen3-32b",
)

_OPENROUTER_PREFERRED_FREE = (
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-32b:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
)

_GEMINI_FLASH_MODELS = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
)

_GEMINI_LITE_MODELS = (
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)

_NVIDIA_MODELS = (
    "meta/llama-3.3-70b-instruct",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "qwen/qwen2.5-72b-instruct",
)


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text or "")))


def has_cjk(text: str) -> bool:
    """Detect unintended Chinese/Japanese/Korean characters leaked into AR/EN outputs."""
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", str(text or "")))


def strip_thinking_tags(raw: str) -> str:
    txt = str(raw or "")
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"```(?:json)?", "", txt, flags=re.I)
    return txt.replace("```", "").strip()


def clean_ascii(text: str, max_len: int = 80) -> str:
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
    return smart_truncate(txt, max_len)


def smart_truncate(text: str, max_len: int) -> str:
    """Truncate strictly at sentence or word boundary — never mid-word."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    # Prefer ending on a complete sentence inside the last 40% of allowed budget
    for sep in (". ", "! ", "? ", "؟ ", "، ", ". ", "؟"):
        idx = cut.rfind(sep)
        if idx >= int(max_len * 0.55):
            return cut[: idx + (1 if sep.strip() in (".", "!", "?", "؟") else 0)].strip()
    sp = cut.rfind(" ")
    if sp >= int(max_len * 0.5):
        return cut[:sp].rstrip(" ,;:-،")
    return cut.strip()


def normalize_for_dedup(text: str) -> str:
    """Normalize punctuation and commas inside numbers ('1,000' -> '1000') for duplicate detection."""
    s = str(text or "").lower()
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def jaccard_similarity(a: str, b: str) -> float:
    na, nb = normalize_for_dedup(a), normalize_for_dedup(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    sa, sb = set(na.split()), set(nb.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def extract_json_object(raw: str) -> Optional[dict]:
    cleaned = strip_thinking_tags(raw)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1], strict=False)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _discover_groq_models(api_key: str) -> list:
    discovered = []
    override = os.getenv("GROQ_MODEL", "").strip()
    if override:
        discovered.append(override)
    try:
        r = requests.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if r.status_code == 200:
            available = []
            for m in r.json().get("data") or []:
                mid = str(m.get("id") or "").strip()
                low = mid.lower()
                if mid and not any(bad in low for bad in _BANNED_MODEL_SUBSTRINGS):
                    available.append(mid)
            for pref in _GROQ_PREFERRED_MODELS:
                if pref in available and pref not in discovered:
                    discovered.append(pref)
            # Put remaining non-deprioritized models ahead of deprioritized ones
            rest_good = [
                m for m in available
                if m not in discovered and not any(d in m.lower() for d in _GROQ_DEPRIORITIZED_SUBSTRINGS)
            ]
            rest_depri = [
                m for m in available
                if m not in discovered and any(d in m.lower() for d in _GROQ_DEPRIORITIZED_SUBSTRINGS)
            ]
            discovered.extend(rest_good)
            discovered.extend(rest_depri)
    except Exception:
        pass
    return (discovered or list(_GROQ_PREFERRED_MODELS))[:5]


def _discover_openrouter_free_models(api_key: str) -> list:
    discovered = []
    override = os.getenv("OPENROUTER_MODEL", "").strip()
    if override:
        discovered.append(override)
    try:
        r = requests.get(
            OPENROUTER_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=12,
        )
        if r.status_code == 200:
            free_ids = []
            for m in r.json().get("data") or []:
                mid = str(m.get("id") or "").strip()
                low = mid.lower()
                if mid.endswith(":free") and not any(bad in low for bad in _BANNED_MODEL_SUBSTRINGS):
                    free_ids.append(mid)
            for pref in _OPENROUTER_PREFERRED_FREE:
                if pref in free_ids and pref not in discovered:
                    discovered.append(pref)
            for mid in free_ids:
                if mid not in discovered:
                    discovered.append(mid)
    except Exception:
        pass
    return (discovered or list(_OPENROUTER_PREFERRED_FREE))[:3]


def _provider_candidates(task: str) -> list:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    nvidia_key = os.getenv("NVIDIA_API_KEY", "").strip()
    ollama_base = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/")

    gemini_override = os.getenv("GEMINI_MODEL", "").strip()
    gemini_models = [gemini_override] if gemini_override else list(
        _GEMINI_LITE_MODELS if task == "creative_en" else _GEMINI_FLASH_MODELS
    )
    nvidia_override = os.getenv("NVIDIA_MODEL", "").strip()
    nvidia_models = [nvidia_override] if nvidia_override else list(_NVIDIA_MODELS[:2])
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()

    registry = {}
    if gemini_key:
        registry["gemini"] = (GEMINI_OPENAI_URL, gemini_key, gemini_models[:2], {})
    if openrouter_key:
        registry["openrouter"] = (
            OPENROUTER_CHAT_URL,
            openrouter_key,
            _discover_openrouter_free_models(openrouter_key),
            {"X-Title": "CortexLabYT"},
        )
    if groq_key:
        registry["groq"] = (GROQ_CHAT_URL, groq_key, _discover_groq_models(groq_key), {})
    if nvidia_key:
        registry["nvidia"] = (NVIDIA_CHAT_URL, nvidia_key, nvidia_models, {})
    if ollama_base:
        # Zero-API-key open-source local backup (e.g., http://localhost:11434/v1)
        ollama_url = ollama_base if ollama_base.endswith("/chat/completions") else f"{ollama_base}/chat/completions"
        registry["ollama"] = (ollama_url, "ollama", [ollama_model], {})

    if task == "creative_en":
        order = ("groq", "ollama", "gemini", "openrouter", "nvidia")
    else:
        order = ("groq", "ollama", "gemini", "openrouter", "nvidia")

    return [(name, *registry[name]) for name in order if name in registry]


def call_json_llm(
    system_msg: str,
    user_msg: str,
    task: str = "analytics_ar",
    temperature: float = 0.65,
    max_tokens: int = 900,
    timeout: int = 28,
    validator: Optional[Callable[[dict], Tuple[bool, str]]] = None,
) -> Tuple[Optional[dict], str]:
    """Call free-tier LLM providers in fallback order and return (parsed_json, source_label)."""
    candidates = _provider_candidates(task)
    if not candidates:
        return None, "local_fallback"

    for provider, url, api_key, models, extra_headers in candidates:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **extra_headers,
        }
        for model_name in models:
            models_exhausted = False
            for use_json_mode in (True, False):
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if use_json_mode:
                    payload["response_format"] = {"type": "json_object"}
                try:
                    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                    if resp.status_code != 200:
                        snippet = (resp.text or "").replace("\n", " ")[:120]
                        print(
                            f"[LLMRouter] {provider}:{model_name} HTTP {resp.status_code} "
                            f"(json_mode={use_json_mode}): {snippet}",
                            flush=True,
                        )
                        if resp.status_code in (401, 403):
                            models_exhausted = True
                            break
                        if resp.status_code == 429:
                            # Per-model quota limit: switch immediately to the next distinct model
                            break
                        if resp.status_code >= 500:
                            time.sleep(1.5)
                            continue
                        if resp.status_code in (400, 404) and not use_json_mode:
                            break
                        continue

                    content = resp.json()["choices"][0]["message"]["content"]
                    if has_cjk(content):
                        print(f"[LLMRouter] Rejected {provider}:{model_name} (CJK leak detected).", flush=True)
                        continue
                    parsed = extract_json_object(content)
                    if not parsed:
                        print(f"[LLMRouter] Rejected {provider}:{model_name} (invalid JSON).", flush=True)
                        continue
                    if validator:
                        ok, reason = validator(parsed)
                        if not ok:
                            print(
                                f"[LLMRouter] Quality gate rejected {provider}:{model_name}: {reason}",
                                flush=True,
                            )
                            continue
                    source = f"{provider}:{model_name}"
                    print(f"[LLMRouter] Success via {source} (task={task}).", flush=True)
                    return parsed, source
                except Exception as exc:
                    print(
                        f"[LLMRouter] Error {provider}:{model_name} (json_mode={use_json_mode}): {str(exc)[:110]}",
                        flush=True,
                    )
            if models_exhausted:
                break

    return None, "local_fallback"
