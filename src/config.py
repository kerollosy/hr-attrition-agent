import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "attrition_model.joblib"
CHROMA_DIR = PROJECT_ROOT / "artifacts" / "chroma_db"
DEFAULT_AGENT_LOG_PATH = PROJECT_ROOT / "logs" / "test_runs.jsonl"

MAX_AGENT_ITERATIONS = 5
HF_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"


def get_llm_config(load_env: bool = True) -> dict[str, str]:
    """Load HuggingFace token, model, and base URL from environment / .env."""
    if load_env:
        load_dotenv()

    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or ""
    ).strip()

    if not api_key or api_key.lower() == "your_api_key_here":
        raise RuntimeError(
            "Missing HuggingFace API key. Set LLM_API_KEY (or HF_TOKEN) in .env."
        )

    return {
        "api_key": api_key,
        "model": os.getenv("LLM_MODEL", "").strip() or DEFAULT_HF_MODEL,
        "base_url": os.getenv("LLM_BASE_URL", "").strip() or HF_BASE_URL,
    }


def build_chat_model() -> ChatOpenAI:
    """Create a ChatOpenAI client pointed at HuggingFace Inference Router."""
    cfg = get_llm_config()
    return ChatOpenAI(
        model=cfg["model"],
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        temperature=0.0,
    )
