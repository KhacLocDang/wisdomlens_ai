"""Text-to-Speech (TTS) service using Google Gemini API."""

from __future__ import annotations

import base64
import asyncio
import io
import logging
import time
import wave

from google import genai
from google.genai import types
from openai import AsyncOpenAI

from app.config import (
    FALLBACK_GEMINI_TTS_MODELS,
    GEMINI_TTS_VOICES,
    get_gemini_api_key,
    get_gemini_tts_model,
    get_gemini_tts_voice,
    get_openai_tts_api_key,
    get_openai_tts_model,
    get_openai_tts_voice,
    normalize_model_id,
)

logger = logging.getLogger(__name__)

_tts_models_cache: list[dict] | None = None
_tts_models_cache_at: float = 0.0
_TTS_MODELS_CACHE_TTL_SECONDS = 600  # 10 minutes
_GEMINI_TTS_API_VERSION = "v1beta"
_OPENAI_REALTIME_TTS_SAMPLE_RATE = 24000
_OPENAI_REALTIME_TTS_TIMEOUT_SECONDS = 180
OPENAI_TTS_MODELS = [
    {"id": "gpt-realtime-2.1-mini", "display_name": "OpenAI Realtime 2.1 Mini"}
]
OPENAI_TTS_VOICES = [
    {"id": voice, "name": voice, "description": "OpenAI Realtime voice"}
    for voice in (
        "alloy",
        "ash",
        "ballad",
        "cedar",
        "coral",
        "echo",
        "marin",
        "sage",
        "shimmer",
        "verse",
    )
]

_TTS_EXCLUDE_FRAGMENTS = (
    "embedding",
    "image",
    "imagen",
    "live",
    "veo",
    "robotics",
    "computer-use",
    "deep-research",
    "aquavision",
    "nano-banana",
    "transcribe",
    "customtools",
)


def _is_tts_gemini_model(model_id: str, supported_actions: list | None = None) -> bool:
    lower = model_id.lower()
    if "gemini" not in lower:
        return False
    if any(fragment in lower for fragment in _TTS_EXCLUDE_FRAGMENTS):
        return False
    if supported_actions:
        actions = {str(a).lower() for a in supported_actions}
        if actions and "generatecontent" not in actions and "generate_content" not in actions:
            if not any("generate" in a and "content" in a for a in actions):
                return False
    # Dedicated TTS & native-audio speech synthesis models in Google Gemini
    if "tts" in lower or "native-audio" in lower or model_id in FALLBACK_GEMINI_TTS_MODELS:
        return True
    return False


def _fallback_tts_model_list() -> list[dict]:
    return [
        {"id": model_id, "display_name": f"Gemini ({model_id})"}
        for model_id in FALLBACK_GEMINI_TTS_MODELS
    ]


def _create_gemini_tts_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version=_GEMINI_TTS_API_VERSION),
    )


def list_tts_models(provider: str = "gemini") -> list[dict]:
    """List Gemini TTS models via Google AI API, with short cache and fallback."""
    if provider == "openai":
        configured_model = get_openai_tts_model()
        return [
            {
                "id": configured_model,
                "display_name": (
                    OPENAI_TTS_MODELS[0]["display_name"]
                    if configured_model == OPENAI_TTS_MODELS[0]["id"]
                    else configured_model
                ),
            }
        ]
    if provider != "gemini":
        raise ValueError(f"Unsupported TTS provider: {provider}")

    global _tts_models_cache, _tts_models_cache_at

    now = time.time()
    if _tts_models_cache is not None and (now - _tts_models_cache_at) < _TTS_MODELS_CACHE_TTL_SECONDS:
        return _tts_models_cache

    api_key = get_gemini_api_key()
    if not api_key:
        return _fallback_tts_model_list()

    try:
        client = _create_gemini_tts_client(api_key)
        models: list[dict] = []
        seen: set[str] = set()

        for item in client.models.list():
            raw_name = getattr(item, "name", None) or ""
            model_id = normalize_model_id(raw_name)
            if not model_id or model_id in seen:
                continue

            supported = getattr(item, "supported_actions", None) or getattr(
                item, "supported_generation_methods", None
            )
            if isinstance(supported, str):
                supported = [supported]

            if not _is_tts_gemini_model(model_id, list(supported) if supported else None):
                continue

            display_name = getattr(item, "display_name", None) or f"Gemini ({model_id})"
            models.append({"id": model_id, "display_name": display_name})
            seen.add(model_id)

        models.sort(key=lambda m: m["id"])
        if not models:
            models = _fallback_tts_model_list()

        _tts_models_cache = models
        _tts_models_cache_at = now
        return models
    except Exception as exc:
        logger.warning("Failed to list Gemini TTS models from API: %s; using fallback", exc)
        return _fallback_tts_model_list()


def list_tts_voices(provider: str = "gemini") -> list[dict]:
    """Return the supported voices for a TTS provider."""
    if provider == "openai":
        configured_voice = get_openai_tts_voice().lower()
        return sorted(
            OPENAI_TTS_VOICES,
            key=lambda voice: (voice["id"].lower() != configured_voice, voice["id"]),
        )
    if provider != "gemini":
        raise ValueError(f"Unsupported TTS provider: {provider}")
    return GEMINI_TTS_VOICES


def resolve_tts_selection(
    provider: str,
    voice: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve the selected or configured model and voice for a provider."""
    if provider == "gemini":
        return (
            (model or get_gemini_tts_model()).strip(),
            (voice or get_gemini_tts_voice()).strip(),
        )
    if provider == "openai":
        return (
            (model or get_openai_tts_model()).strip(),
            (voice or get_openai_tts_voice()).strip(),
        )
    raise ValueError(f"Unsupported TTS provider: {provider}")


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    bit_depth: int = 16,
) -> bytes:
    """Wrap raw PCM audio bytes in a standard WAV container."""
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(bit_depth // 8)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return wav_buffer.getvalue()


def synthesize_speech(
    text: str,
    voice: str | None = None,
    model: str | None = None,
    language: str = "vi",
) -> tuple[bytes, str]:
    """Generate audio speech from text using Google Gemini API.

    Returns:
        tuple[bytes, str]: (audio_bytes, mime_type)
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text content cannot be empty for speech synthesis")

    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured for Text-to-Speech")

    model_id = normalize_model_id(model or get_gemini_tts_model())
    voice_name = (voice or get_gemini_tts_voice()).strip()

    # Validate voice name against supported prebuilt voices
    supported_voices = {v["id"].lower(): v["id"] for v in GEMINI_TTS_VOICES}
    if voice_name.lower() in supported_voices:
        voice_name = supported_voices[voice_name.lower()]
    else:
        voice_name = "Aoede"

    if language == "vi":
        prompt = (
            "Hãy đọc to đoạn văn sau bằng tiếng Việt với giọng điệu tự nhiên, "
            "truyền cảm, rõ ràng và đúng ngữ điệu. KHÔNG thêm bất kỳ lời dẫn hay bình luận nào:\n\n"
            f"{clean_text}"
        )
    else:
        prompt = (
            "Please read the following text aloud clearly and naturally with "
            "expressive pacing. Do NOT include any introductory or concluding remarks:\n\n"
            f"{clean_text}"
        )

    client = _create_gemini_tts_client(api_key)

    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name,
                        )
                    )
                ),
            ),
        )
    except Exception as exc:
        logger.exception("Gemini TTS API request failed: %s", exc)
        raise RuntimeError(f"Gemini TTS request failed: {exc}") from exc

    audio_bytes: bytes | None = None
    mime_type: str = "audio/wav"

    if hasattr(response, "candidates") and response.candidates:
        for candidate in response.candidates:
            content = getattr(candidate, "content", None)
            if content and getattr(content, "parts", None):
                for part in content.parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data is not None:
                        raw_data = getattr(inline_data, "data", None)
                        if isinstance(raw_data, str):
                            audio_bytes = base64.b64decode(raw_data)
                        elif isinstance(raw_data, bytes):
                            audio_bytes = raw_data

                        part_mime = getattr(inline_data, "mime_type", None) or ""
                        if part_mime:
                            mime_type = part_mime
                        break
            if audio_bytes:
                break

    if not audio_bytes:
        raise RuntimeError("Gemini TTS returned an empty audio response")

    # If format is raw PCM or L16, convert to standard playable WAV container
    if (
        "pcm" in mime_type.lower()
        or "l16" in mime_type.lower()
        or "raw" in mime_type.lower()
        or not audio_bytes.startswith(b"RIFF")
    ):
        if not audio_bytes.startswith(b"ID3") and not audio_bytes.startswith(b"\xff\xfb"):  # not MP3
            audio_bytes = pcm_to_wav(audio_bytes, sample_rate=24000)
            mime_type = "audio/wav"

    return audio_bytes, mime_type


class _OpenAIRealtimeTTSError(RuntimeError):
    """Safe, user-facing failure from the OpenAI Realtime TTS adapter."""


async def _synthesize_openai_realtime_audio(
    text: str,
    voice: str,
    model: str,
    language: str,
    api_key: str,
) -> bytes:
    language_instruction = (
        "Read the provided text exactly as written in Vietnamese. Do not translate, "
        "summarize, paraphrase, or add any words."
        if language == "vi"
        else "Read the provided text exactly as written in English. Do not translate, "
        "summarize, paraphrase, or add any words."
    )

    async with AsyncOpenAI(api_key=api_key) as client:
        async with client.realtime.connect(model=model) as connection:
            await connection.session.update(
                session={
                    "type": "realtime",
                    "model": model,
                    "instructions": language_instruction,
                    "output_modalities": ["audio"],
                    "audio": {
                        "output": {
                            "format": {
                                "type": "audio/pcm",
                                "rate": _OPENAI_REALTIME_TTS_SAMPLE_RATE,
                            },
                            "voice": voice,
                        }
                    },
                }
            )
            await connection.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }
            )
            await connection.response.create()

            audio_parts: list[bytes] = []
            async for event in connection:
                if event.type == "error":
                    raise _OpenAIRealtimeTTSError(
                        "OpenAI Realtime returned an error while generating speech."
                    )
                if event.type == "response.output_audio.delta":
                    try:
                        audio_parts.append(base64.b64decode(event.delta, validate=True))
                    except (ValueError, TypeError) as exc:
                        raise _OpenAIRealtimeTTSError(
                            "OpenAI Realtime returned invalid audio data."
                        ) from exc
                elif event.type == "response.done":
                    if event.response.status != "completed":
                        raise _OpenAIRealtimeTTSError(
                            "OpenAI Realtime did not complete speech generation."
                        )
                    break
            else:
                raise _OpenAIRealtimeTTSError(
                    "OpenAI Realtime disconnected before speech generation completed."
                )

    pcm_audio = b"".join(audio_parts)
    if not pcm_audio:
        raise _OpenAIRealtimeTTSError("OpenAI Realtime returned empty audio.")
    if len(pcm_audio) % 2:
        raise _OpenAIRealtimeTTSError("OpenAI Realtime returned invalid PCM audio.")
    return pcm_audio


def synthesize_openai_speech(
    text: str,
    voice: str | None = None,
    model: str | None = None,
    language: str = "vi",
    project_id: str | None = None,
) -> tuple[bytes, str]:
    """Generate WAV audio from text using OpenAI's Realtime API.

    This synchronous adapter matches the existing Gemini TTS service contract.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text content cannot be empty for speech synthesis")

    api_key = get_openai_tts_api_key(project_id)
    if not api_key:
        project_label = project_id or "default"
        raise ValueError(
            f"OpenAI TTS API key is not configured for project '{project_label}'"
        )

    model_id = (model or get_openai_tts_model()).strip()
    voice_name = (voice or get_openai_tts_voice()).strip()
    if not model_id or not voice_name:
        raise ValueError("OpenAI TTS model and voice must not be empty")

    try:
        pcm_audio = asyncio.run(
            asyncio.wait_for(
                _synthesize_openai_realtime_audio(
                    text=clean_text,
                    voice=voice_name,
                    model=model_id,
                    language=language,
                    api_key=api_key,
                ),
                timeout=_OPENAI_REALTIME_TTS_TIMEOUT_SECONDS,
            )
        )
    except asyncio.TimeoutError as exc:
        raise _OpenAIRealtimeTTSError("OpenAI Realtime TTS request timed out.") from exc
    except _OpenAIRealtimeTTSError:
        raise
    except Exception as exc:
        logger.warning("OpenAI Realtime TTS request failed (%s)", type(exc).__name__)
        raise _OpenAIRealtimeTTSError(
            "OpenAI Realtime TTS request failed. Check the OpenAI configuration and retry."
        ) from exc

    return pcm_to_wav(pcm_audio, sample_rate=_OPENAI_REALTIME_TTS_SAMPLE_RATE), "audio/wav"


def synthesize_tts(
    text: str,
    provider: str = "gemini",
    voice: str | None = None,
    model: str | None = None,
    language: str = "vi",
    project_id: str | None = None,
) -> tuple[bytes, str]:
    """Synthesize speech with the requested provider; Gemini remains the default."""
    if provider == "gemini":
        return synthesize_speech(text, voice=voice, model=model, language=language)
    if provider == "openai":
        return synthesize_openai_speech(
            text,
            voice=voice,
            model=model,
            language=language,
            project_id=project_id,
        )
    raise ValueError(f"Unsupported TTS provider: {provider}")
