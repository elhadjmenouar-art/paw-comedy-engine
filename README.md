# CortexLabYT Physics & Math Shorts Engine

Automated 60fps procedural physics and mathematics YouTube Shorts pipeline for **@CortexLabYT** (`Science & Technology`, category `28`, `en-US`).

## Architecture
- **Stage 1 (`stage1_produce.yml`):** Generates procedural physics/math simulations (`media_engine.py`, `audio_synth.py`, `qa_gates.py`, `video_and_qa.py`), exact numerical facts (`engine_facts.py`), automated **9:16 cover thumbnails** (`thumbnail_gen.py`), and enforces strict physics/math lock (`niche_guard.py`). Copy uses existing `GROQ_API_KEY` with optional zero-key local Ollama backup (`OLLAMA_BASE_URL`) and verified local fallback.
- **Stage 2 (`stage2_publish.yml`):** Runs `publisher.py --check-oauth` to confirm `youtube.force-ssl`, validates niche-lock + MP4 integrity, uploads directly via **YouTube Data API v3** (`videos.insert` + `status.publishAt`), uploads the generated 9:16 cover via **`thumbnails.set`**, assigns thematic playlists, posts an optional science-emoji first comment, and logs Pacific-Time quota (`state_store.py`).
- **Stage 3 (`stage3_growth_brain.yml`):** Age-gated (48h+) Bayesian ranking, one-time title retesting (zero-view videos are kept, never auto-deleted), safe rate-limited physics/math comment replies, and concise Telegram digests & failure alerts (`notifier.py`). Community Posts are intentionally excluded because YouTube Data API v3 has no official endpoint for them.

## Existing Secrets Used (No Extra Paid Keys Required)
- YouTube: `YOUTUBE_API_KEY`, `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN` (`youtube.force-ssl` scope)
- LLM: `GROQ_API_KEY` (optional zero-key local backup via variable `OLLAMA_BASE_URL`)
- Alerts & Digests: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`

## Optional Repository Variables
- `PAUSE_PIPELINE=true` — pauses Stage 1 & 2
- `DRY_RUN_PUBLISH=true` — validates upload, niche-lock, and thumbnail without calling `videos.insert`
- `AUTO_PIN_FIRST_COMMENT=true` — posts top-level discussion prompt on immediate public uploads
- `AUTO_REPLY_COMMENTS=true` — enables live rate-limited comment replies (defaults to `false`, draft-only)
- `AUTO_RETEST_TITLES=true` — enables one-time live title retests after 48h (defaults to `false`, draft-only)