# rustclips

**Turn long videos into viral 9:16 shorts with the AI subscription you already pay for.**
No Gemini key, no per-token bill.

rustclips is a fork of [OpenShorts](https://github.com/mutonby/openshorts) (MIT).
OpenShorts is an excellent open-source OpusClip alternative, but self-hosting it
means bringing your own Gemini, ElevenLabs and fal.ai keys and paying per token.
rustclips keeps the whole pipeline and moves every Gemini call onto your
ChatGPT, Claude or Nous subscription through
[Hermes Agent](https://github.com/NousResearch/hermes-agent).

![A podcast and the vertical clip made from it: both speakers stacked, captions on the seam](screenshots/split-before-after.gif)

<sub>OpenShorts output. Source: [Turn the Tables with Dan and Shoshana Jordan](https://www.youtube.com/watch?v=-KbQj_vboOU), Heritage of Faith, licensed CC BY.</sub>

## What you get

Everything from OpenShorts' clip generator:

- **Moment picking**: the transcript is scored in windows, the best moments
  come back as 15-60 s clips with a hook line, titles and a virality score
- **9:16 reframing**: face tracking, two speakers stacked (SPLIT),
  screencasts, blurred background, picked per video
- **Captions** with word timestamps (faster-whisper, local), several styles
- **Clip editor**: word-level cuts, segments, framing, fast re-renders
- **Hook overlays**, YouTube Studio titles, AI editor effects

What changes:

| | OpenShorts self-hosted | rustclips |
|---|---|---|
| Moment picker, hooks, titles | Gemini API key, per token | your subscription via Hermes |
| Layout and screencast detection (frames) | Gemini API key | your subscription (images) |
| Silent videos, AI editor | Gemini video upload | your subscription, video as stills |
| AI thumbnails (image generation) | Gemini API key | still needs a Gemini key |
| Transcription, tracking, rendering | local | local |
| Upload-Post key | required before the dashboard makes clips | optional, only for posting |

Details, limits and the security notes: **[docs/subscription-mode.md](docs/subscription-mode.md)**.

## Quickstart

1. Install [Hermes Agent](https://github.com/NousResearch/hermes-agent), log in
   to your subscription with `hermes model`, and turn on its API server in
   `~/.hermes/.env`:

   ```bash
   API_SERVER_ENABLED=true
   API_SERVER_HOST=127.0.0.1
   API_SERVER_KEY=<a long random string>
   ```

   ```bash
   hermes gateway
   ```

2. Configure rustclips:

   ```bash
   cp .env.example .env
   # in .env:
   LLM_PROVIDER=hermes
   LLM_API_KEY=<the same API_SERVER_KEY>
   # with Docker also: LLM_BASE_URL=http://host.docker.internal:8642/v1
   ```

3. Run it:

   ```bash
   docker compose up --build
   ```

   Dashboard: http://localhost:5175

Without Docker: `pip install -r requirements.txt`, then
`uvicorn app:app --host 127.0.0.1 --port 8000`, and `npm install && npm run dev`
in `dashboard/`.

Your existing Gemini key still works: leave `LLM_PROVIDER` unset and rustclips
behaves like OpenShorts.

**Have Google AI Pro or Ultra?** Those plans include monthly Gemini API credits
that you claim in Google AI Studio. Put that key in `GEMINI_API_KEY`, leave
`LLM_PROVIDER` unset, and the original Gemini pipeline (with native video
understanding) runs on your plan's credits. See
[docs/subscription-mode.md](docs/subscription-mode.md#google-ai-pro-gemini-credits).

## Roadmap

- Learn from real numbers: feed the views and retention of published clips back
  into the moment picker, so the "virality score" stops being a guess
- One-command install without Docker
- Local text-to-speech for dubbing

## Only clip what you may use

Your own videos, Creative Commons material with attribution, or videos from a
creator's official clipping campaign.

## License

MIT, like OpenShorts. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The
`cloud/` directory comes from OpenShorts under its own commercial license
(`cloud/LICENSE`); rustclips does not use it (it is only active with
`BILLING_ENABLED`). The original OpenShorts README is kept in
[docs/openshorts-README.md](docs/openshorts-README.md).

rustclips is not affiliated with OpenShorts, Nous Research, OpenAI, Anthropic or Google.
