import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "attrition_model.joblib"
CHROMA_DIR = ARTIFACTS_DIR / "chroma_db"
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_AGENT_LOG_PATH = LOGS_DIR / "test_runs.jsonl"

MAX_AGENT_ITERATIONS = 5

HF_BASE_URL = "https://router.huggingface.co/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

_PLACEHOLDER_KEYS = {"", "your_api_key_here", "changeme"}

_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "huggingface": "Qwen/Qwen2.5-72B-Instruct",
    "openai_compatible": "gpt-4o-mini",
    "ollama": "llama3.1",
}


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str
    base_url: str | None = None


def _is_valid_key(raw_value: str) -> bool:
    return bool(raw_value) and raw_value.lower() not in _PLACEHOLDER_KEYS


def _resolve_api_key(load_env: bool = True) -> tuple[str, str | None]:
    """Read the LLM API key from environment variables, inferring provider when obvious."""
    if load_env:
        load_dotenv(override=False)

    candidates = (
        ("LLM_API_KEY", None),
        ("OPENAI_API_KEY", "openai"),
        ("GEMINI_API_KEY", "gemini"),
        ("GOOGLE_API_KEY", "gemini"),
        ("GROQ_API_KEY", "groq"),
        ("HF_TOKEN", "huggingface"),
        ("HUGGINGFACEHUB_API_TOKEN", "huggingface"),
    )
    for env_name, inferred_provider in candidates:
        value = os.getenv(env_name, "").strip()
        if _is_valid_key(value):
            return value, inferred_provider

    return "", None


def _infer_provider_from_key(api_key: str) -> str:
    if api_key.startswith("AIza"):
        return "gemini"
    if api_key.startswith("gsk_"):
        return "groq"
    if api_key.startswith("hf_"):
        return "huggingface"
    if api_key.startswith("sk-"):
        return "openai"
    return "openai"


def get_llm_config(load_env: bool = True) -> LLMConfig:
    """Load LLM provider, model, API key, and optional base URL from environment/.env."""
    if load_env:
        load_dotenv(override=False)

    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    api_key, env_inferred_provider = _resolve_api_key(load_env=False)

    if explicit_provider:
        provider = explicit_provider
    elif base_url:
        provider = "openai_compatible"
    elif env_inferred_provider:
        provider = env_inferred_provider
    elif api_key:
        provider = _infer_provider_from_key(api_key)
    else:
        provider = "openai"

    if provider != "ollama" and not api_key:
        raise RuntimeError(
            "Missing valid LLM API key. Set LLM_API_KEY (or OPENAI_API_KEY, GEMINI_API_KEY, "
            "GROQ_API_KEY, HF_TOKEN) in .env, or set LLM_PROVIDER=ollama for local Ollama."
        )

    model = os.getenv("LLM_MODEL", "").strip() or _DEFAULT_MODELS.get(provider, "gpt-4o-mini")

    if provider == "huggingface" and not base_url:
        base_url = HF_BASE_URL
    elif provider == "groq" and not base_url:
        base_url = GROQ_BASE_URL
    elif provider == "ollama":
        if not base_url:
            base_url = OLLAMA_BASE_URL
        if not api_key:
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
