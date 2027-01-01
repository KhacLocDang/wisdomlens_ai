import os
import re
import socket
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv

try:
    load_dotenv()
except (PermissionError, OSError):
    pass


def use_fake_answers() -> bool:
    return os.getenv("USE_FAKE_ANSWERS", "false").lower() in ("1", "true", "yes")


def use_rag() -> bool:
    return os.getenv("USE_RAG", "false").lower() in ("1", "true", "yes")


def get_rag_min_score() -> float:
    """Minimum cosine score a chunk needs before it is used as RAG context."""
    try:
        return float(os.getenv("RAG_MIN_SCORE", "0.35"))
    except ValueError:
        return 0.35


def get_ai_provider() -> str:
    """Default AI provider (gemini, claude, openai). Defaults to gemini."""
    return os.getenv("AI_PROVIDER", "gemini").strip().lower()


def get_gemini_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or None


# Used when Gemini models.list() fails or returns nothing useful.
FALLBACK_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]


def get_gemini_model() -> str:
    return normalize_model_id(os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))


def get_claude_api_key() -> str | None:
    return os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or None


FALLBACK_CLAUDE_MODELS = [
    "claude-3-7-sonnet-20250219",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
]


def get_claude_model() -> str:
    return os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-20241022").strip()


def get_claude_max_tokens() -> int:
    try:
        value = int(os.getenv("CLAUDE_MAX_TOKENS", "8192"))
    except ValueError:
        return 8192
    return value if value > 0 else 8192


def get_openai_api_key() -> str | None:
    return os.getenv("OPENAI_API_KEY") or None


_OPENAI_TTS_PROJECT_SLUG_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _configured_openai_tts_project_slugs() -> list[str] | None:
    raw = os.getenv("OPENAI_TTS_PROJECTS", "").strip()
    if not raw:
        return None

    parts = [part.strip() for part in raw.split(",")]
    slugs = [part.lower() for part in parts if part]
    if not slugs:
        raise ValueError(
            "OPENAI_TTS_PROJECTS is configured but contains no valid project slugs"
        )
    if len(slugs) != len(parts):
        raise ValueError(
            "OPENAI_TTS_PROJECTS contains empty project slugs"
        )
    if len(slugs) != len(set(slugs)):
        raise ValueError("OPENAI_TTS_PROJECTS contains duplicate project slugs")
    invalid = [slug for slug in slugs if not _OPENAI_TTS_PROJECT_SLUG_PATTERN.fullmatch(slug)]
    if invalid:
        raise ValueError(
            "OPENAI_TTS_PROJECTS slugs must contain only lowercase letters, numbers, and underscores"
        )
    return slugs


def get_openai_tts_default_project_id() -> str:
    slugs = _configured_openai_tts_project_slugs()
    if slugs is None:
        return "default"

    configured = os.getenv("OPENAI_TTS_DEFAULT_PROJECT", "default").strip().lower()
    if configured not in slugs:
        raise ValueError(
            "OPENAI_TTS_DEFAULT_PROJECT must match a project slug in OPENAI_TTS_PROJECTS"
        )
    return configured


def get_openai_tts_projects() -> list[dict]:
    slugs = _configured_openai_tts_project_slugs()
    if slugs is None:
        return [{"id": "default", "name": "Default Project", "is_default": True}]

    default_project_id = get_openai_tts_default_project_id()
    projects = []
    for slug in slugs:
        env_suffix = slug.upper()
        name = os.getenv(
            f"OPENAI_TTS_PROJECT_{env_suffix}_NAME",
            slug,
        ).strip()
        projects.append(
            {
                "id": slug,
                "name": name or slug,
                "is_default": slug == default_project_id,
            }
        )
    return projects


def get_openai_tts_project_name(project_id: str | None = None) -> str:
    slugs = _configured_openai_tts_project_slugs()
    selected = (project_id or get_openai_tts_default_project_id()).strip().lower()

    if slugs is None:
        if selected != "default":
            raise ValueError(f"Unknown OpenAI TTS project: {selected}")
        return "Default Project"
    if selected not in slugs:
        raise ValueError(f"Unknown OpenAI TTS project: {selected}")

    env_suffix = selected.upper()
    name = os.getenv(
        f"OPENAI_TTS_PROJECT_{env_suffix}_NAME",
        selected,
    ).strip()
    return name or selected


def get_openai_tts_api_key(project_id: str | None = None) -> str | None:
    slugs = _configured_openai_tts_project_slugs()
    selected = (project_id or get_openai_tts_default_project_id()).strip().lower()

    if slugs is None:
        if selected != "default":
            raise ValueError(f"Unknown OpenAI TTS project: {selected}")
        return get_openai_api_key()

    if selected not in slugs:
        raise ValueError(f"Unknown OpenAI TTS project: {selected}")

    env_suffix = selected.upper()
    return os.getenv(f"OPENAI_TTS_PROJECT_{env_suffix}_API_KEY") or None


FALLBACK_OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "o3-mini",
    "gpt-4-turbo",
]


def get_openai_model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()


def get_openai_tts_model() -> str:
    return os.getenv("OPENAI_TTS_MODEL", "gpt-realtime-2.1-mini").strip()


def get_openai_tts_voice() -> str:
    return os.getenv("OPENAI_TTS_VOICE", "marin").strip()


def get_embedding_api_key() -> str | None:
    return os.getenv("EMBEDDING_API_KEY") or os.getenv("GEMINI_API_KEY") or None


def get_embedding_model() -> str:
    return normalize_model_id(os.getenv("EMBEDDING_MODEL", "gemini-embedding-2-preview"))


# Gemini Text-to-Speech (TTS) configuration
FALLBACK_GEMINI_TTS_MODELS = [
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
    "gemini-2.5-pro-preview-tts",
]

GEMINI_TTS_VOICES = [
    {"id": "Aoede", "name": "Aoede", "description": "Expressive & Melodic (Nữ)"},
    {"id": "Kore", "name": "Kore", "description": "Warm & Natural (Nữ)"},
    {"id": "Puck", "name": "Puck", "description": "Neutral & Clear (Nam)"},
    {"id": "Charon", "name": "Charon", "description": "Deep & Steady (Nam)"},
    {"id": "Fenrir", "name": "Fenrir", "description": "Authoritative & Resonant (Nam)"},
]


def get_gemini_tts_model() -> str:
    return normalize_model_id(os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts"))


def get_gemini_tts_voice() -> str:
    return os.getenv("GEMINI_TTS_VOICE", "Aoede").strip()


def get_audio_storage_root() -> Path:
    configured = os.getenv("AUDIO_STORAGE_ROOT")
    if configured:
        root = Path(configured).expanduser()
    else:
        root = Path(__file__).resolve().parents[2] / "data" / "audio"
    root.mkdir(parents=True, exist_ok=True)
    return root


def normalize_model_id(model_id: str) -> str:
    """Strip 'models/' prefix so IDs match generate_content."""
    name = (model_id or "").strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


def get_database_url() -> str:
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://wisdomlens:wisdomlens@postgres:5432/wisdomlens",
    )

    # Ensure we always use psycopg2 dialect (SQLAlchemy 2.1+ defaults to psycopg3
    # when scheme is plain "postgresql://", but we only have psycopg2-binary installed).
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    elif database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql+psycopg2://", 1)

    parsed = urlparse(database_url)
    if parsed.hostname == "postgres":
        try:
            socket.getaddrinfo(parsed.hostname, None)
            return database_url
        except OSError:
            fallback_netloc = parsed.netloc.replace("postgres", "127.0.0.1", 1)
            return urlunparse(parsed._replace(netloc=fallback_netloc))

    return database_url
