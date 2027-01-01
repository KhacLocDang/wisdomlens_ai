import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services import tts_service

client = TestClient(app)


def test_list_tts_models_uses_v1beta(monkeypatch):
    observed = {}

    class FakeModels:
        def list(self):
            return [
                SimpleNamespace(
                    name="models/gemini-3.8-flash-tts",
                    display_name="Gemini 3.8 Flash TTS",
                    supported_actions=["generateContent"],
                )
            ]

    def fake_client(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(tts_service, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(tts_service.genai, "Client", fake_client)
    monkeypatch.setattr(tts_service, "_tts_models_cache", None)
    monkeypatch.setattr(tts_service, "_tts_models_cache_at", 0.0)

    models = tts_service.list_tts_models()

    assert [model["id"] for model in models] == ["gemini-3.8-flash-tts"]
    assert observed["http_options"].api_version == "v1beta"


def test_synthesize_speech_uses_v1beta(monkeypatch):
    observed = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            observed["generate_content"] = kwargs
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(
                                        data=b"RIFFtest-audio",
                                        mime_type="audio/wav",
                                    )
                                )
                            ]
                        )
                    )
                ]
            )

    def fake_client(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(tts_service, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(tts_service.genai, "Client", fake_client)

    audio, mime_type = tts_service.synthesize_speech(
        "Test speech",
        model="gemini-2.5-flash-preview-tts",
    )

    assert audio == b"RIFFtest-audio"
    assert mime_type == "audio/wav"
    assert observed["http_options"].api_version == "v1beta"
    assert observed["generate_content"]["model"] == "gemini-2.5-flash-preview-tts"


def test_synthesize_openai_speech_uses_realtime_and_wraps_pcm_as_wav(monkeypatch):
    observed: dict[str, Any] = {}
    pcm_audio = b"\x01\x00\x02\x00"

    class FakeConnection:
        def __init__(self):
            self.session = SimpleNamespace(update=self._record_session_update)
            self.conversation = SimpleNamespace(
                item=SimpleNamespace(create=self._record_item_create)
            )
            self.response = SimpleNamespace(create=self._record_response_create)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def _record_session_update(self, **kwargs):
            observed["session"] = kwargs["session"]

        async def _record_item_create(self, **kwargs):
            observed["item"] = kwargs["item"]

        async def _record_response_create(self):
            observed["response_created"] = True

        def __aiter__(self):
            async def events():
                yield SimpleNamespace(
                    type="response.output_audio.delta",
                    delta=base64.b64encode(pcm_audio).decode("ascii"),
                )
                yield SimpleNamespace(
                    type="response.done",
                    response=SimpleNamespace(status="completed"),
                )

            return events()

    class FakeClient:
        def __init__(self, **kwargs):
            observed["client"] = kwargs
            self.realtime = SimpleNamespace(
                connect=lambda **connect_kwargs: self._connect(**connect_kwargs)
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        def _connect(self, **kwargs):
            observed["connect"] = kwargs
            return FakeConnection()

    monkeypatch.setattr(tts_service, "get_openai_tts_api_key", lambda project_id=None: "test-key")
    monkeypatch.setattr(tts_service, "AsyncOpenAI", FakeClient)

    audio, mime_type = tts_service.synthesize_openai_speech(
        "Xin chào.",
        voice="marin",
        model="gpt-realtime-2.1-mini",
    )

    with wave.open(io.BytesIO(audio), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(wav_file.getnframes()) == pcm_audio

    assert mime_type == "audio/wav"
    assert observed["connect"] == {"model": "gpt-realtime-2.1-mini"}
    assert observed["session"]["output_modalities"] == ["audio"]
    assert observed["session"]["audio"]["output"]["voice"] == "marin"
    assert observed["item"]["content"] == [{"type": "input_text", "text": "Xin chào."}]
    assert observed["response_created"] is True


def test_synthesize_openai_speech_rejects_missing_key(monkeypatch):
    monkeypatch.setattr(tts_service, "get_openai_tts_api_key", lambda project_id=None: None)

    try:
        tts_service.synthesize_openai_speech("Xin chào.")
    except ValueError as exc:
        assert "API key" in str(exc)
    else:
        raise AssertionError("Expected missing OpenAI API key to be rejected")


def test_synthesize_openai_speech_rejects_empty_audio(monkeypatch):
    class FakeConnection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        session = SimpleNamespace(update=lambda **kwargs: asyncio.sleep(0))
        conversation = SimpleNamespace(
            item=SimpleNamespace(create=lambda **kwargs: asyncio.sleep(0))
        )
        response = SimpleNamespace(create=lambda: asyncio.sleep(0))

        def __aiter__(self):
            async def events():
                yield SimpleNamespace(
                    type="response.done",
                    response=SimpleNamespace(status="completed"),
                )

            return events()

    class FakeClient:
        def __init__(self, **kwargs):
            self.realtime = SimpleNamespace(
                connect=lambda **connect_kwargs: FakeConnection()
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(tts_service, "get_openai_tts_api_key", lambda project_id=None: "test-key")
    monkeypatch.setattr(tts_service, "AsyncOpenAI", FakeClient)

    try:
        tts_service.synthesize_openai_speech("Xin chào.")
    except RuntimeError as exc:
        assert "empty audio" in str(exc)
    else:
        raise AssertionError("Expected an empty OpenAI audio response to fail")


def test_list_tts_voices():
    response = client.get("/tts/voices")
    assert response.status_code == 200
    voices = response.json()
    assert len(voices) > 0
    voice_ids = [v["id"] for v in voices]
    assert "Aoede" in voice_ids
    assert "Puck" in voice_ids


def test_list_openai_tts_models_and_voices():
    models_response = client.get("/tts/models", params={"provider": "openai"})
    voices_response = client.get("/tts/voices", params={"provider": "openai"})

    assert models_response.status_code == 200
    assert models_response.json() == [
        {"id": "gpt-realtime-2.1-mini", "display_name": "OpenAI Realtime 2.1 Mini"}
    ]
    assert voices_response.status_code == 200
    assert "marin" in [voice["id"] for voice in voices_response.json()]


def test_list_openai_tts_projects(monkeypatch):
    monkeypatch.setattr(
        "app.main.get_openai_tts_projects",
        lambda: [
            {"id": "default", "name": "Default Project", "is_default": False},
            {"id": "project_one", "name": "Project thứ nhất", "is_default": True},
        ],
    )

    response = client.get("/tts/projects", params={"provider": "openai"})

    assert response.status_code == 200
    assert response.json() == [
        {"id": "default", "name": "Default Project", "is_default": False},
        {"id": "project_one", "name": "Project thứ nhất", "is_default": True},
    ]


def test_openai_tts_project_registry(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_TTS_PROJECTS", "default,project_one")
    monkeypatch.setenv("OPENAI_TTS_DEFAULT_PROJECT", "project_one")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_DEFAULT_NAME", "Default Project")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_DEFAULT_API_KEY", "default-key")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_PROJECT_ONE_NAME", "Project thứ nhất")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_PROJECT_ONE_API_KEY", "project-one-key")

    assert config.get_openai_tts_default_project_id() == "project_one"
    assert config.get_openai_tts_projects() == [
        {"id": "default", "name": "Default Project", "is_default": False},
        {"id": "project_one", "name": "Project thứ nhất", "is_default": True},
    ]
    assert config.get_openai_tts_api_key("project_one") == "project-one-key"
    assert config.get_openai_tts_project_name("project_one") == "Project thứ nhất"


def test_openai_tts_legacy_key_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_TTS_PROJECTS", raising=False)
    monkeypatch.delenv("OPENAI_TTS_DEFAULT_PROJECT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")

    assert config.get_openai_tts_api_key() == "legacy-key"
    assert config.get_openai_tts_project_name() == "Default Project"


def test_openai_tts_unknown_project_does_not_fallback(monkeypatch):
    monkeypatch.setenv("OPENAI_TTS_PROJECTS", "default,project_one")
    monkeypatch.setenv("OPENAI_TTS_DEFAULT_PROJECT", "default")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_DEFAULT_API_KEY", "default-key")
    monkeypatch.setenv("OPENAI_TTS_PROJECT_PROJECT_ONE_API_KEY", "project-one-key")

    try:
        config.get_openai_tts_api_key("unknown")
    except ValueError as exc:
        assert "Unknown OpenAI TTS project" in str(exc)
    else:
        raise AssertionError("Unknown project should not fallback")


def test_openai_tts_malformed_registry_does_not_fallback(monkeypatch):
    monkeypatch.setenv("OPENAI_TTS_PROJECTS", ",,")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")

    try:
        config.get_openai_tts_api_key()
    except ValueError as exc:
        assert "contains no valid project slugs" in str(exc)
    else:
        raise AssertionError("Malformed registry should not fallback to legacy key")


def test_openai_tts_missing_selected_key_does_not_fallback(monkeypatch):
    monkeypatch.setenv("OPENAI_TTS_PROJECTS", "default,project_one")
    monkeypatch.setenv("OPENAI_TTS_DEFAULT_PROJECT", "default")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
    monkeypatch.delenv("OPENAI_TTS_PROJECT_DEFAULT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_TTS_PROJECT_PROJECT_ONE_API_KEY", raising=False)

    assert config.get_openai_tts_api_key("project_one") is None


def test_tts_endpoints_reject_unknown_provider():
    assert client.get("/tts/models", params={"provider": "unknown"}).status_code == 422
    assert client.get("/tts/voices", params={"provider": "unknown"}).status_code == 422


def test_tts_synthesize_validation_empty_text():
    response = client.post(
        "/tts/synthesize",
        json={"text": "   ", "language": "vi"},
    )
    assert response.status_code == 400


def test_tts_synthesize_success(monkeypatch):
    import io
    import wave

    # Create dummy 0.1s WAV bytes
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00" * 4800)
    dummy_wav_bytes = wav_buffer.getvalue()

    def fake_synthesize_tts(
        text,
        provider="gemini",
        voice=None,
        model=None,
        language="vi",
        project_id=None,
    ):
        assert len(text) > 0
        assert provider == "gemini"
        return dummy_wav_bytes, "audio/wav"

    monkeypatch.setattr("app.main.synthesize_tts", fake_synthesize_tts)

    response = client.post(
        "/tts/synthesize",
        json={
            "text": "Cuộc sống là một chuỗi những trải nghiệm và học hỏi.",
            "voice": "Aoede",
            "model": "gemini-2.0-flash",
            "language": "vi",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert len(response.content) == len(dummy_wav_bytes)


def test_tts_synthesize_routes_to_openai_provider(monkeypatch):
    observed = {}

    def fake_synthesize_tts(**kwargs):
        observed.update(kwargs)
        return b"fake-wav", "audio/wav"

    monkeypatch.setattr("app.main.synthesize_tts", fake_synthesize_tts)

    response = client.post(
        "/tts/synthesize",
        json={
            "text": "Xin chào.",
            "provider": "openai",
            "project_id": "project_one",
            "voice": "marin",
            "model": "gpt-realtime-2.1-mini",
            "language": "vi",
        },
    )

    assert response.status_code == 200
    assert observed == {
        "text": "Xin chào.",
        "provider": "openai",
        "project_id": "project_one",
        "voice": "marin",
        "model": "gpt-realtime-2.1-mini",
        "language": "vi",
    }


def test_tts_synthesize_unknown_openai_project(monkeypatch):
    monkeypatch.setattr(
        "app.main.synthesize_tts",
        lambda **kwargs: (_ for _ in ()).throw(
            ValueError("Unknown OpenAI TTS project: unknown")
        ),
    )

    response = client.post(
        "/tts/synthesize",
        json={
            "text": "Xin chào.",
            "provider": "openai",
            "project_id": "unknown",
        },
    )

    assert response.status_code == 400
    assert "Unknown OpenAI TTS project" in response.json()["detail"]


def test_tts_synthesize_defaults_to_gemini(monkeypatch):
    observed = {}

    def fake_synthesize_tts(**kwargs):
        observed.update(kwargs)
        return b"fake-wav", "audio/wav"

    monkeypatch.setattr("app.main.synthesize_tts", fake_synthesize_tts)

    response = client.post("/tts/synthesize", json={"text": "Xin chào."})

    assert response.status_code == 200
    assert observed["provider"] == "gemini"
    assert observed["project_id"] is None
