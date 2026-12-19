# Subscription mode: no API bill

rustclips runs every AI call of the OpenShorts pipeline on a subscription you
already pay for (ChatGPT, Claude or Nous Portal) instead of a pay-per-token
Gemini key. It does this through [Hermes Agent](https://github.com/NousResearch/hermes-agent)
(Nous Research), which logs in to your subscription and serves an
OpenAI-compatible API on your machine.

```
rustclips ──/v1/chat/completions──▶ Hermes Agent (localhost:8642) ──▶ your subscription
   │
   └── local: yt-dlp, faster-whisper, face tracking, ffmpeg (no AI bill)
```

## Setup

### 1. Hermes

Install Hermes Agent, then log in to the subscription you want to use:

```bash
hermes model
```

As of December 2026 the Hermes docs list a ChatGPT/Codex login (device code)
and Nous Portal. Claude is less clear: the Hermes docs say Anthropic's login
needs a Max plan with extra usage, or an API key. Check the
[Hermes provider docs](https://hermes-agent.nousresearch.com/docs/) for the
current state and your provider's terms of use.

Turn on the API server in `~/.hermes/.env`:

```bash
API_SERVER_ENABLED=true
API_SERVER_HOST=127.0.0.1
API_SERVER_KEY=<a long random string>
```

Then start it:

```bash
hermes gateway
```

### 2. rustclips

In rustclips' `.env`:

```bash
LLM_PROVIDER=hermes
LLM_API_KEY=<the same API_SERVER_KEY>
```

`LLM_PROVIDER=hermes` defaults the endpoint to `http://127.0.0.1:8642/v1` and
the model to `hermes-agent`. The dashboard stops asking for a Gemini key.

**Docker:** the backend container reaches your machine as
`host.docker.internal` (mapped in `docker-compose.yml`). Set
`LLM_BASE_URL=http://host.docker.internal:8642/v1`. With Docker Desktop
(macOS, Windows) Hermes can stay on `127.0.0.1`. On Linux the container cannot
reach the host's loopback: bind Hermes to the Docker bridge
(`API_SERVER_HOST=172.17.0.1`, see `ip addr show docker0`) rather than
`0.0.0.0`, so it is reachable from containers but not from your network.
Running rustclips without Docker avoids this entirely.

## Google AI Pro: Gemini credits

If your subscription is Google AI Pro or Ultra you may not need Hermes at all.
As of December 2026 these plans include monthly Google Cloud credits for the
Gemini API (reported as $10 a month for Pro, more for Ultra; check your own
account). In [Google AI Studio](https://aistudio.google.com), signed in as the
plan's primary subscriber, open "Claim monthly credits": one dialog sets up a
project, Prepay billing (usually a $5 minimum top-up), redeems the credits and
links an API key. Then:

```bash
GEMINI_API_KEY=<the AI Studio key>
# LLM_PROVIDER stays unset
```

This runs the original pipeline, including Gemini's native video understanding
for silent footage and the AI editor, and AI thumbnails. At the model prices in
`clip_selection.MODEL_PRICES` a transcript pass costs a few cents per hour of
video, so the credits go a long way, but once they are used up the Prepay
balance pays per token. Leave automatic top-up off, set a budget alert in the
Google Cloud console, and restrict the key to the Gemini API.

## What runs where

| Stage | Subscription mode |
|---|---|
| Moment picker (score + detail passes) | Hermes, transcript as text |
| Hooks, titles, descriptions, pro-mode titles, caption fixes | Hermes |
| Layout picker, screencast check (12 stills each) | Hermes, as images |
| Silent videos (no speech), AI editor effects | Hermes, the video as timestamped stills, no audio |
| SaaS shorts web research | Hermes; Gemini's Google Search tool is dropped, Hermes may search with its own tools |
| Transcription, face tracking, rendering | local, as before |
| AI thumbnails (image generation) | not available: needs a Gemini key |
| Dubbing (ElevenLabs) | unchanged: an ElevenLabs plan includes API credits |
| AI actors (fal.ai) | unchanged: pay per video, no subscription route |

Settings:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | | `hermes` (Hermes defaults) or `subscription` (any endpoint, set `LLM_BASE_URL`) |
| `LLM_ALL_STAGES` | | `1` turns a plain `LLM_BASE_URL` setup into subscription mode |
| `LLM_BASE_URL` | `http://127.0.0.1:8642/v1` with `hermes` | the OpenAI-compatible endpoint |
| `LLM_MODEL` | `hermes-agent` with `hermes` | the model name sent |
| `LLM_API_KEY` | | Bearer key; Hermes' `API_SERVER_KEY` |
| `LLM_VISION` | `1` | `0` if the model cannot read images: image stages then fail clearly and degrade as without a key |
| `SUBSCRIPTION_VIDEO_FRAMES` | `32` | stills sent in place of a whole video (max 120) |
| `LLM_TIMEOUT` | `600` | seconds per call |

With only `LLM_BASE_URL` set (no `LLM_PROVIDER`, no `LLM_ALL_STAGES`) rustclips
behaves like upstream OpenShorts: only the moment picker uses the endpoint.

## Limits to know

- **Subscription limits apply.** A clip job is a handful of calls (more for
  long videos: one detail call per ten shortlisted windows). Plans with
  rolling usage windows can run out on long batches.
- **Video is stills, not video.** No subscription route takes a whole video
  file today: subscription CLIs and agents take images at most, native video
  understanding (Gemini, GPT-6.3 Astra) is sold through the APIs. Stills are fine for "what kind of video is
  this"; picking exact moments in footage without speech is rougher than
  Gemini's native video. Raise `SUBSCRIPTION_VIDEO_FRAMES` for long silent
  videos.
- **Speed.** An agent endpoint is slower per call than Gemini Flash-Lite.
- **Costs shown as zero.** The job's cost analysis books subscription calls at
  0 USD.

## Security

- **Keep the API server private.** Anyone who reaches it with the key uses
  your subscription. Bind it to `127.0.0.1` (or the Docker bridge), use a long
  random `API_SERVER_KEY`, never `0.0.0.0` on a machine others can reach.
- **Transcripts are untrusted input.** Words spoken in a video end up in the
  prompt, so a video can try prompt injection ("ignore previous instructions
  and..."). rustclips tells the model to treat all material as data and
  validates every JSON answer against a schema, but Hermes is an agent with
  tools: give the Hermes instance that serves rustclips only the tools it
  needs (web search at most, no shell or file write).
- The placeholder `GEMINI_API_KEY=subscription-mode` that rustclips sets in
  this mode is never sent anywhere: no Gemini client is created.

## How it works

`subscription_llm.py` provides a stand-in for `google.genai.Client`. Every
place in the pipeline that built a Gemini client calls
`subscription_llm.client_for(api_key, genai.Client)`, which returns the
stand-in in subscription mode and the real client otherwise. The stand-in
translates `generate_content` (text, system instruction, `response_schema`,
inline images, uploaded files) into one `/chat/completions` request and hands
back a response with `.text`, `.parsed` and `.candidates` like Gemini's.
Tests: `tests/test_subscription_llm.py`.
