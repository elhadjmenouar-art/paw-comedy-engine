# CortexLabYT Physics & Math Shorts Engine

Automated 60fps procedural physics and geometry YouTube Shorts pipeline for **@CortexLabYT** (`Science & Technology`, `en-US`).

## Architecture
- **Stage 1 (`stage1_produce.yml`):** Generates procedural physics simulations (`media_engine.py`, `audio_synth.py`, `qa_gates.py`, `video_and_qa.py`) with exact simulation facts (`engine_facts.py`) and multi-provider LLM copy routing (`llm_router.py`: Gemini Flash -> OpenRouter `:free` -> Groq -> NVIDIA NIM -> local fallback).
- **Stage 2 (`stage2_publish.yml`):** Direct resumable upload to YouTube via **YouTube Data API v3** (`videos.insert` + `status.publishAt`), thematic playlist assignment, optional first comment, and Pacific-Time quota tracking (`state_store.py`).
- **Stage 3 (`stage3_growth_brain.yml`):** Age-gated (48h+) Bayesian performance ranking, one-time title retesting (never auto-deletes zero-view videos), rate-limited content-aware comment replies, Community Post drafts, and concise Telegram daily digests.

## Required Secrets
- YouTube publishing & analytics: `YOUTUBE_API_KEY`, `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`
- LLM providers (at least one recommended): `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`
- Telegram digest: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`

## Optional Repository Variables
- `PAUSE_PIPELINE=true` — pauses Stage 1 & 2
- `DRY_RUN_PUBLISH=true` — validates Stage 2 upload payload without calling `videos.insert`
- `AUTO_PIN_FIRST_COMMENT=true` — posts top-level discussion prompt on immediate public uploads
- `AUTO_REPLY_COMMENTS=true` — enables live rate-limited comment replies (defaults to `false`, draft-only)
- `AUTO_RETEST_TITLES=true` — enables one-time live title retests after 48h (defaults to `false`, draft-only)