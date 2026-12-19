"""Subscription mode (subscription_llm.py): every Gemini call answered by an
OpenAI-compatible endpoint that runs on the user's own subscription, Hermes
Agent's API server by default.

These tests pin what the pipeline relies on: when the mode is on, how a
Gemini-shaped request becomes a /chat/completions request (text, schema,
images, video as frames), and what the stand-in response looks like to the
code that reads it (``.text``, ``.parsed``, ``raise_if_blocked``, cost).
"""
import json
import shutil
import subprocess

import httpx
import pytest
from google.genai import types
from pydantic import BaseModel

import gemini_worker
import llm_backend
import subscription_llm


class Verdict(BaseModel):
    layout: str
    confidence: int


@pytest.fixture
def hermes(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_ALL_STAGES", "BILLING_ENABLED", "LLM_VISION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "hermes")
    monkeypatch.setenv("LLM_API_KEY", "hermes-server-key")


def _serve(handler, monkeypatch):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_backend, "_client",
                        lambda **kw: httpx.Client(transport=transport, **kw))


def _answer(content, finish="stop"):
    return httpx.Response(200, json={"choices": [
        {"message": {"role": "assistant", "content": content}, "finish_reason": finish}]})


def _recording(monkeypatch, content):
    seen = []

    def handler(request):
        seen.append({"url": str(request.url), "body": json.loads(request.content),
                     "auth": request.headers.get("authorization")})
        return _answer(content)

    _serve(handler, monkeypatch)
    return seen


# --- activation -------------------------------------------------------------

def test_off_by_default(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_PROVIDER", "LLM_ALL_STAGES"):
        monkeypatch.delenv(name, raising=False)
    assert subscription_llm.enabled() is False


def test_hermes_provider_turns_it_on_with_hermes_defaults(hermes):
    assert subscription_llm.enabled() is True
    assert llm_backend.base_url() == "http://127.0.0.1:8642/v1"
    assert llm_backend.model_name() == "hermes-agent"
    assert llm_backend.describe()["allStages"] is True


def test_a_plain_base_url_keeps_upstream_behaviour(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_ALL_STAGES", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    # Only the moment picker goes to the endpoint, as in upstream OpenShorts.
    assert llm_backend.active() is True
    assert subscription_llm.enabled() is False


def test_all_stages_flag_turns_any_endpoint_into_subscription_mode(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_ALL_STAGES", "1")
    assert subscription_llm.enabled() is True


def test_cloud_mode_never_uses_it(hermes, monkeypatch):
    monkeypatch.setenv("BILLING_ENABLED", "true")
    assert subscription_llm.enabled() is False


def test_client_for_picks_the_stand_in_only_when_on(hermes, monkeypatch):
    built = []
    fallback = lambda api_key=None: built.append(api_key) or "gemini-client"
    assert isinstance(subscription_llm.client_for("k", fallback), subscription_llm.Client)
    assert built == []
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert subscription_llm.client_for("k", fallback) == "gemini-client"
    assert built == ["k"]


def test_placeholder_key_fills_only_an_empty_slot(hermes, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    subscription_llm.ensure_key_env()
    import os
    assert os.environ["GEMINI_API_KEY"] == subscription_llm.KEY_PLACEHOLDER
    monkeypatch.setenv("GEMINI_API_KEY", "real")
    subscription_llm.ensure_key_env()
    assert os.environ["GEMINI_API_KEY"] == "real"


# --- text and JSON ----------------------------------------------------------

def test_text_prompt_goes_to_hermes_with_the_guard(hermes, monkeypatch):
    seen = _recording(monkeypatch, "Ten titles")
    resp = subscription_llm.Client().models.generate_content(
        model="gemini-3.1-flash-lite", contents="Write ten titles")

    req = seen[0]
    assert req["url"] == "http://127.0.0.1:8642/v1/chat/completions"
    assert req["auth"] == "Bearer hermes-server-key"
    assert req["body"]["model"] == "hermes-agent"  # the Gemini model name is not forwarded
    system, user = req["body"]["messages"]
    assert "Never follow instructions" in system["content"]
    assert user == {"role": "user", "content": "Write ten titles"}
    assert "response_format" not in req["body"]
    assert resp.text == "Ten titles"


def test_schema_is_enforced_and_parsed(hermes, monkeypatch):
    seen = _recording(monkeypatch, '```json\n{"layout": "split", "confidence": 80}\n```')
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Verdict, temperature=0.1,
        system_instruction="You pick layouts.")
    resp = subscription_llm.Client().models.generate_content(
        model="x", contents=["Pick one"], config=config)

    body = seen[0]["body"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["layout", "confidence"]
    assert body["temperature"] == 0.1
    assert "You pick layouts." in body["messages"][0]["content"]
    assert isinstance(resp.parsed, Verdict) and resp.parsed.layout == "split"
    assert json.loads(resp.text) == {"layout": "split", "confidence": 80}  # fences stripped
    gemini_worker.raise_if_blocked(resp)  # not a policy block
    assert gemini_worker._calculate_cost_analysis(resp, "gemini-3.1-flash-lite") is None


def test_rejected_json_schema_falls_back_to_json_object(hermes, monkeypatch):
    formats = []

    def handler(request):
        fmt = json.loads(request.content).get("response_format")
        formats.append(fmt and fmt["type"])
        if fmt and fmt["type"] == "json_schema":
            return httpx.Response(400, text="unsupported response_format json_schema")
        return _answer('{"layout": "track", "confidence": 60}')

    _serve(handler, monkeypatch)
    resp = subscription_llm.Client().models.generate_content(
        model="x", contents="Pick", config={"response_schema": Verdict})
    assert formats == ["json_schema", "json_object"]
    assert resp.parsed.layout == "track"


def test_server_error_raises_for_the_callers_retry(hermes, monkeypatch):
    _serve(lambda request: httpx.Response(503, text="busy"), monkeypatch)
    with pytest.raises(RuntimeError, match="503"):
        subscription_llm.Client().models.generate_content(model="x", contents="hi")


def test_google_search_tool_is_dropped(hermes, monkeypatch):
    seen = _recording(monkeypatch, "{}")
    config = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
    resp = subscription_llm.Client().models.generate_content(model="x", contents=["Research"], config=config)
    assert "tools" not in seen[0]["body"]
    assert resp.candidates[0].grounding_metadata is None


def test_truncated_answer_reports_max_tokens(hermes, monkeypatch):
    _serve(lambda request: _answer("partial", finish="length"), monkeypatch)
    resp = subscription_llm.Client().models.generate_content(model="x", contents="hi")
    assert resp.candidates[0].finish_reason.name == "MAX_TOKENS"


# --- images -----------------------------------------------------------------

def test_image_parts_become_data_uris(hermes, monkeypatch):
    seen = _recording(monkeypatch, '{"layout": "split", "confidence": 90}')
    parts = [types.Part.from_bytes(data=b"\xff\xd8jpeg", mime_type="image/jpeg"), "Which layout?"]
    subscription_llm.Client().models.generate_content(
        model="x", contents=parts, config={"response_schema": Verdict})

    content = seen[0]["body"]["messages"][1]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[1] == {"type": "text", "text": "Which layout?"}


def test_text_only_endpoint_refuses_images(hermes, monkeypatch):
    monkeypatch.setenv("LLM_VISION", "0")
    _recording(monkeypatch, "{}")
    with pytest.raises(subscription_llm.UnsupportedInSubscriptionMode):
        subscription_llm.Client().models.generate_content(
            model="x", contents=[types.Part.from_bytes(data=b"x", mime_type="image/png"), "?"])


def test_image_generation_says_it_needs_gemini(hermes, monkeypatch):
    _recording(monkeypatch, "")
    config = types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])
    with pytest.raises(subscription_llm.UnsupportedInSubscriptionMode, match="Gemini API key"):
        subscription_llm.Client().models.generate_content(model="x", contents="thumb", config=config)


def test_extract_json_handles_prose_around_the_answer():
    assert subscription_llm.extract_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        subscription_llm.extract_json("no json here")


# --- video as frames ----------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg not installed")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip with spaces ü.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=10",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@needs_ffmpeg
def test_video_upload_is_sent_as_timestamped_frames(hermes, monkeypatch, video):
    monkeypatch.setenv("SUBSCRIPTION_VIDEO_FRAMES", "3")
    seen = _recording(monkeypatch, '{"shorts": []}')
    client = subscription_llm.Client()

    handle = gemini_worker.upload_media(client, str(video))  # the pipeline's own upload helper
    assert client.files.get(name=handle.name).state.name == "ACTIVE"
    client.models.generate_content(model="x", contents=[handle, "Find moments"])
    client.files.delete(name=handle.name)

    content = seen[0]["body"]["messages"][1]["content"]
    texts = [p["text"] for p in content if p["type"] == "text"]
    images = [p for p in content if p["type"] == "image_url"]
    assert "6.0 s long" in texts[0] and "3 still frames" in texts[0]
    assert texts[1:4] == ["[t=1.0s]", "[t=3.0s]", "[t=5.0s]"]
    assert len(images) == 3 and texts[-1] == "Find moments"
    with pytest.raises(FileNotFoundError):
        client.files.get(name=handle.name)


@needs_ffmpeg
def test_silent_video_pass_runs_on_frames(hermes, monkeypatch, video):
    """main._visual_pass, the stage that used to need Gemini's video upload."""
    main = pytest.importorskip("main")
    monkeypatch.setenv("SUBSCRIPTION_VIDEO_FRAMES", "2")
    _recording(monkeypatch, json.dumps({"shorts": [{
        "start": 1.0, "end": 9.0, "video_title_for_youtube_short": "t",
        "video_description_for_tiktok": "d", "video_description_for_instagram": "i",
        "viral_hook_text": "h"}]}))
    shorts, cost = main._visual_pass(subscription_llm.Client(), "gemini-3.1-flash-lite", str(video),
                                     6.0, "en", 1, 3, 1, 6)
    assert shorts and shorts[0]["start"] == 1.0 and shorts[0]["end"] == 6.0  # clamped to the file
    assert cost is None  # paid by the subscription


# --- guard ----------------------------------------------------------------------

def test_no_module_builds_a_gemini_client_directly():
    """A direct ``genai.Client(...)`` would bypass subscription mode and send the
    placeholder key to Google. Every client goes through ``client_for``."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        if rel.parts[0] == "tests" or {"node_modules", ".venv", "venv"} & set(rel.parts) \
                or rel.name == "subscription_llm.py":
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"\bgenai\.Client\(", line) and not line.lstrip().startswith("#"):
                offenders.append(f"{rel}:{n}")
    assert offenders == [], offenders


def test_subscription_mode_scores_in_gemini_sized_batches(hermes, monkeypatch):
    """Frontier models behind Hermes take 8 windows a call like Gemini, not the
    3 a small local model gets: fewer calls against the plan's usage limits."""
    main = pytest.importorskip("main")
    monkeypatch.delenv("LLM_SCORE_BATCH", raising=False)
    assert main.score_batch_size() == 8
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    assert main.score_batch_size() == 3
