"""Lightweight Telegram notification & failure alert helper for all CortexLabYT pipeline stages."""

import html
import requests
import config


def send_telegram_message(text: str, timeout: int = 20) -> bool:
    token = config.TELEGRAM_BOT_TOKEN
    chat_id = config.TELEGRAM_CHAT_ID
    if not token or not chat_id:
        print("[Notifier] Telegram secrets missing; skipping notification.", flush=True)
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": str(text)[:3900],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=timeout,
        )
        if resp.status_code == 200:
            return True
        print(f"[Notifier] Telegram HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[Notifier] Telegram send error: {str(exc)[:120]}", flush=True)
    return False


def send_telegram_alert(stage: str, title: str, detail: str) -> bool:
    """Send a concise high-signal failure or safety-block alert."""
    safe_stage = html.escape(str(stage or "Pipeline"), quote=False)
    safe_title = html.escape(str(title or "Error"), quote=False)
    safe_detail = html.escape(str(detail or "")[:900], quote=False)
    msg = (
        f"🚨 <b>CortexLabYT Alert [{safe_stage}]</b>\n"
        f"<b>{safe_title}</b>\n"
        f"<code>{safe_detail}</code>"
    )
    return send_telegram_message(msg)
