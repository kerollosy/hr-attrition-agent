from pathlib import Path
from typing import Literal

import chromadb
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator

CHROMA_DIR = "artifacts/chroma_db"
COLLECTION_NAME = "hr_policies"
TOOL_NAME = "search_hr_policies_tool"

# Module-level cache so we only open the persistent ChromaDB collection once
_COLLECTION = None


def _get_collection():
    """Return the cached ChromaDB collection, failing cleanly if not built yet."""
    global _COLLECTION
    if _COLLECTION is None:
        chroma_path = Path(CHROMA_DIR)
        if not chroma_path.exists():
            raise FileNotFoundError(f"ChromaDB directory not found: {chroma_path}")
        client = chromadb.PersistentClient(path=str(chroma_path))
        _COLLECTION = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=DefaultEmbeddingFunction(),
        )
    return _COLLECTION


class PolicySearchInput(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Natural-language HR policy or retention guideline search query.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of top matching policy passages to return (1 to 10).",
    )
    policy_id: Literal[
        "POL-01",
        "POL-02",
        "POL-03",
        "POL-04",
        "POL-05",
        "POL-06",
    ] | None = Field(
        default=None,
        description="Optional Policy ID filter (POL-01 through POL-06).",
    )

    @field_validator("query", mode="before")
    @classmethod
    def validate_query_text(cls, value):
        if not isinstance(value, str):
            raise ValueError("Query must be a string.")
        return value.strip()

    @field_validator("policy_id", mode="before")
    @classmethod
    def normalize_policy_id(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("policy_id must be a string such as 'POL-01'.")
        cleaned = value.strip().upper()
        return cleaned or None


def search_hr_policies_raw(
    query: str,
    top_k: int = 3,
    policy_id: str | None = None,
) -> dict:
    """Plain Python function: easy to test without any LLM."""
    try:
        validated = PolicySearchInput(query=query, top_k=top_k, policy_id=policy_id)
    except ValidationError as e:
        details = [
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "validation_error",
            "message": "Invalid HR policy search parameters.",
            "hint": "Provide a non-empty query string (at least 2 characters), top_k between 1 and 10, and an optional valid policy_id (POL-01 to POL-06).",
            "details": details,
        }

    try:
        collection = _get_collection()
        where_filter = {"policy_id": validated.policy_id} if validated.policy_id else None

        if where_filter is not None:
            available_count = len(collection.get(where=where_filter, include=[])["ids"])
        else:
            available_count = collection.count()

        if available_count == 0:
            return {
                "status": "ok",
                "tool": TOOL_NAME,
                "query": validated.query,
                "policy_id_filter": validated.policy_id,
                "total_results": 0,
                "results": [],
            }

        query_kwargs = {
            "query_texts": [validated.query],
            "n_results": min(validated.top_k, available_count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        raw = collection.query(**query_kwargs)
    except (FileNotFoundError, NotFoundError, ValueError) as e:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "vector_db_unavailable",
            "message": "ChromaDB HR policy collection is unavailable.",
            "hint": "Internal problem. Run 'uv run python src/rag/ingest_chroma.py' to build the local vector store.",
            "details": str(e),
        }
    except Exception as e:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "search_failed",
            "message": "Unexpected error during HR policy search.",
            "hint": "Internal problem. Do not ask the user for input.",
            "details": str(e),
        }

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results = []
    for rank, (chunk_id, passage, meta, distance) in enumerate(
        zip(ids, documents, metadatas, distances),
        start=1,
    ):
        meta = meta or {}
        relevance_score = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
        results.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "policy_id": meta.get("policy_id"),
                "doc_title": meta.get("doc_title"),
                "section": meta.get("section"),
                "category": meta.get("category"),
                "source_file": meta.get("source_file"),
                "relevance_score": relevance_score,
                "passage": passage,
            }
        )

    return {
        "status": "ok",
        "tool": TOOL_NAME,
        "query": validated.query,
        "policy_id_filter": validated.policy_id,
        "total_results": len(results),
        "results": results,
    }


@tool(args_schema=PolicySearchInput.model_json_schema())
def search_hr_policies_tool(**kwargs) -> dict:
    """Search official HR policies, employee development documents, and retention
    guidelines stored in ChromaDB using semantic search.
    Use this tool for policy rules, overtime/burnout guidance, flexible work,
    compensation reviews, learning & development budgets, internal mobility, or
    manager retention check-in guides. Optionally filter by policy_id (POL-01 to POL-06).
    Returns structured JSON with ranked passages, policy IDs, sections, and relevance scores,
    or a structured error."""
    return search_hr_policies_raw(
        query=kwargs.get("query", ""),
        top_k=kwargs.get("top_k", 3),
        policy_id=kwargs.get("policy_id"),
    )
