import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "attrition_model.joblib"
CHROMA_DIR = ARTIFACTS_DIR / "chroma_db"
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_LOG_FILE = LOGS_DIR / "test_runs.jsonl"

MAX_ITERATIONS = 5

_PLACEHOLDER_KEYS = {"", "your_api_key_here", "changeme"}


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str
    base_url: str | None = None


def _resolve_api_key() -> tuple[str, str | None]:
    """Read the LLM API key from environment variables, inferring provider if obvious."""
    load_dotenv(override=False)

    raw_llm_key = os.getenv("LLM_API_KEY", "").strip()
    if raw_llm_key and raw_llm_key not in _PLACEHOLDER_KEYS:
        return raw_llm_key, None

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key and openai_key not in _PLACEHOLDER_KEYS:
        return openai_key, "openai"

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        gemini_key = os.getenv(env_name, "").strip()
        if gemini_key and gemini_key not in _PLACEHOLDER_KEYS:
            return gemini_key, "gemini"

    return "", None


def has_valid_llm_config() -> bool:
    """Return True if an LLM API key is configured or local Ollama is selected."""
    load_dotenv(override=False)
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider == "ollama":
        return True
    api_key, _ = _resolve_api_key()
    return bool(api_key)


def get_llm_config() -> LLMConfig:
    """Load LLM provider, model, API key, and optional base URL from environment/.env."""
    load_dotenv(override=False)

    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    api_key, inferred_provider = _resolve_api_key()

    if explicit_provider:
        provider = explicit_provider
    elif base_url:
        provider = "openai_compatible"
    elif inferred_provider:
        provider = inferred_provider
    elif api_key.startswith("AIza"):
        provider = "gemini"
    elif api_key.startswith("gsk_"):
        provider = "groq"
    else:
        provider = "openai"

    if provider != "ollama" and not api_key:
        raise ValueError(
            "Missing valid LLM_API_KEY in .env or environment. "
            "Set LLM_API_KEY (and optionally LLM_PROVIDER=openai|gemini|groq|openai_compatible|ollama, "
            "LLM_MODEL, LLM_BASE_URL), or run 'uv run python src/cli.py --demo' for offline demo mode."
        )

    default_models = {
        "openai": "gpt-4o-mini",
        "gemini": "gemini-2.5-flash",
        "groq": "openai/gpt-oss-120b",
        "openai_compatible": "gpt-4o-mini",
        "ollama": "llama3.1",
    }
    model = os.getenv("LLM_MODEL", "").strip() or default_models.get(provider, "gpt-4o-mini")

    if provider == "groq" and not base_url:
        base_url = "https://api.groq.com/openai/v1"
    if provider == "ollama" and not base_url:
        base_url = "http://localhost:11434/v1"
    if provider == "ollama" and not api_key:
        api_key = "ollama"

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def build_chat_model(temperature: float = 0.0):
    """Instantiate the configured LangChain chat model."""
    cfg = get_llm_config()

    if cfg.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.model,
            google_api_key=cfg.api_key,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    kwargs: dict = {
        "model": cfg.model,
        "api_key": cfg.api_key,
        "temperature": temperature,
    }
    if cfg.provider == "groq":
        kwargs["max_tokens"] = 1536
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    return ChatOpenAI(**kwargs)
