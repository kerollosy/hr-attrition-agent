import re
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

HR_DOCS_DIR = Path("data/hr_docs")
CHROMA_DIR = Path("artifacts/chroma_db")
COLLECTION_NAME = "hr_policies"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120

_POLICY_ID_RE = re.compile(r"\b(POL-\d{2})\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#\s+(?:POL-\d{2}:\s*)?(.+)$", re.MULTILINE)
_CATEGORY_RE = re.compile(r"^\*\*Category:\*\*\s*(.+)$", re.MULTILINE)
_SECTION_SPLIT_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def get_embedding_function():
    """Return ChromaDB's local ONNX all-MiniLM-L6-v2 embedding function."""
    return DefaultEmbeddingFunction()


def parse_policy_document(file_path: Path) -> dict:
    """Read a Markdown HR policy file and extract document-level metadata."""
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Policy document is empty: {file_path}")

    policy_match = _POLICY_ID_RE.search(text)
    if not policy_match:
        raise ValueError(f"Missing Policy ID (e.g. POL-01) in {file_path}")
    policy_id = policy_match.group(1).upper()

    title_match = _HEADING_RE.search(text)
    doc_title = title_match.group(1).strip() if title_match else file_path.stem

    category_match = _CATEGORY_RE.search(text)
    category = category_match.group(1).strip() if category_match else "HR Policy"

    return {
        "policy_id": policy_id,
        "doc_title": doc_title,
        "category": category,
        "source_file": file_path.name,
        "text": text,
    }


def _split_long_text(text: str, max_length: int, overlap: int) -> list[str]:
    """Split text along paragraph, sentence, or word boundaries with overlap."""
    cleaned = text.strip()
    if len(cleaned) <= max_length:
        return [cleaned] if cleaned else []

    safe_overlap = max(0, min(overlap, max_length // 2))
    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + max_length, total_len)
        if end < total_len:
            window = cleaned[start:end]
            split_at = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if split_at > max_length // 3:
                end = start + split_at + (1 if cleaned[start + split_at] == "." else 0)

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(start + 1, end - safe_overlap)
        # Align next chunk start to a clean word boundary when overlapping
        if next_start > start + 1 and cleaned[next_start - 1] not in (" ", "\n"):
            space_after = cleaned.find(" ", next_start, end)
            if space_after != -1:
                next_start = space_after + 1
        start = next_start

    return chunks


def _extract_sections(text: str, fallback_title: str) -> list[tuple[str, str]]:
    """Split a Markdown document into (section_title, section_body) pairs."""
    matches = list(_SECTION_SPLIT_RE.finditer(text))
    if not matches:
        return [(fallback_title, text)]

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        section_title = match.group(1).strip()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((section_title, body))
    return sections


def chunk_markdown_document(
    doc: dict,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Split a parsed policy document into section-aware overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    policy_id = doc["policy_id"]
    doc_title = doc["doc_title"]
    sections = _extract_sections(doc["text"], fallback_title=doc_title)

    chunks: list[dict] = []
    chunk_index = 0

    for section_title, body in sections:
        prefix = f"[{policy_id} | {doc_title} — {section_title}]\n"
        body_budget = max(120, chunk_size - len(prefix))
        parts = _split_long_text(body, max_length=body_budget, overlap=chunk_overlap)

        for part in parts:
            chunks.append(
                {
                    "id": f"{policy_id.lower()}_chunk_{chunk_index:03d}",
                    "text": f"{prefix}{part}",
                    "metadata": {
                        "policy_id": policy_id,
                        "doc_title": doc_title,
                        "section": section_title,
                        "category": doc["category"],
                        "source_file": doc["source_file"],
                        "chunk_index": chunk_index,
                    },
                }
            )
            chunk_index += 1

    return chunks


def ingest_documents(
    docs_dir: Path = HR_DOCS_DIR,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_function=None,
) -> dict:
    """Ingest all Markdown HR documents into a persistent local ChromaDB collection."""
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"HR docs directory not found: {docs_path}")

    md_files = sorted(docs_path.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown (.md) policy files found in: {docs_path}")

    all_chunks: list[dict] = []
    policy_ids: list[str] = []

    for md_file in md_files:
        doc = parse_policy_document(md_file)
        policy_ids.append(doc["policy_id"])
        all_chunks.extend(
            chunk_markdown_document(
                doc,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    chroma_path = Path(chroma_dir)
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Recreate collection so repeated runs don't duplicate chunks
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    ef = (
        embedding_function
        if embedding_function is not None
        else get_embedding_function()
    )
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[chunk["id"] for chunk in all_chunks],
        documents=[chunk["text"] for chunk in all_chunks],
        metadatas=[chunk["metadata"] for chunk in all_chunks],
    )

    return {
        "documents_processed": len(md_files),
        "chunks_stored": len(all_chunks),
        "collection_name": collection_name,
        "chroma_dir": str(chroma_path),
        "policy_ids": policy_ids,
    }


if __name__ == "__main__":
    summary = ingest_documents()
    print(
        f"Ingested {summary['documents_processed']} documents "
        f"({summary['chunks_stored']} chunks) into '{summary['collection_name']}' "
        f"at {summary['chroma_dir']}."
    )
    print("Policy IDs:", ", ".join(summary["policy_ids"]))
