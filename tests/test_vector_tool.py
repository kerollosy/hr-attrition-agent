from pathlib import Path

import pytest

from src.rag.ingest_chroma import chunk_markdown_document, parse_policy_document
from src.tools.vector_tool import search_hr_policies_raw, search_hr_policies_tool

EXPECTED_RESULT_KEYS = {
    "rank",
    "chunk_id",
    "policy_id",
    "doc_title",
    "section",
    "category",
    "source_file",
    "relevance_score",
    "passage",
}


def test_chunking_preserves_metadata_and_sections():
    doc = parse_policy_document(Path("data/hr_docs/pol02_overtime_burnout.md"))
    chunks = chunk_markdown_document(doc)

    assert doc["policy_id"] == "POL-02"
    assert len(chunks) >= 4

    ids = [chunk["id"] for chunk in chunks]
    assert ids == [f"pol-02_chunk_{i:03d}" for i in range(len(chunks))]

    for chunk in chunks:
        assert chunk["text"].strip()
        meta = chunk["metadata"]
        assert meta["policy_id"] == "POL-02"
        assert meta["source_file"] == "pol02_overtime_burnout.md"
        assert meta["section"].strip()

    # Verify small chunk_size + overlap splits cleanly without losing metadata
    small_chunks = chunk_markdown_document(doc, chunk_size=260, chunk_overlap=40)
    assert len(small_chunks) > len(chunks)
    assert [c["id"] for c in small_chunks] == [
        f"pol-02_chunk_{i:03d}" for i in range(len(small_chunks))
    ]


@pytest.mark.parametrize(
    ("query", "expected_policy_id"),
    [
        ("hybrid work schedule remote days stipend work life balance", "POL-01"),
        ("overtime weekly monthly cap mandatory cooldown burnout recovery", "POL-02"),
        ("off-cycle salary review monthly income pay equity market band", "POL-03"),
        ("annual learning development budget tuition reimbursement training tracks", "POL-04"),
        ("internal transfer lateral mobility promotion readiness career progression", "POL-05"),
        ("stay interview questions 30-60-90 day retention check-in guide", "POL-06"),
    ],
)
def test_semantic_search_returns_relevant_policy(query, expected_policy_id):
    out = search_hr_policies_raw(query=query, top_k=3)

    assert out["status"] == "ok"
    assert out["tool"] == "search_hr_policies_tool"
    assert out["total_results"] == 3
    assert len(out["results"]) == 3

    top_hit = out["results"][0]
    assert EXPECTED_RESULT_KEYS.issubset(top_hit.keys())
    assert top_hit["rank"] == 1
    assert top_hit["policy_id"] == expected_policy_id
    assert 0.0 <= top_hit["relevance_score"] <= 1.0
    assert top_hit["passage"].strip()


def test_policy_id_filter():
    upper_out = search_hr_policies_raw(
        query="support programs",
        top_k=4,
        policy_id="POL-04",
    )
    assert upper_out["status"] == "ok"
    assert upper_out["policy_id_filter"] == "POL-04"
    assert upper_out["total_results"] >= 1
    assert all(item["policy_id"] == "POL-04" for item in upper_out["results"])

    lower_out = search_hr_policies_raw(
        query="support programs",
        top_k=4,
        policy_id="pol-04",
    )
    assert lower_out["status"] == "ok"
    assert lower_out["policy_id_filter"] == "POL-04"
    assert all(item["policy_id"] == "POL-04" for item in lower_out["results"])


def test_top_k_exceeding_matching_chunks_does_not_crash():
    out = search_hr_policies_raw(
        query="flexible work",
        top_k=10,
        policy_id="POL-01",
    )
    assert out["status"] == "ok"
    assert 1 <= out["total_results"] <= 10
    assert len(out["results"]) == out["total_results"]
    assert all(item["policy_id"] == "POL-01" for item in out["results"])


@pytest.mark.parametrize(
    ("query", "top_k", "policy_id"),
    [
        ("", 3, None),
        ("   ", 3, None),
        ("a", 3, None),
        ("overtime policy", 0, None),
        ("overtime policy", 11, None),
        ("overtime policy", 3, "POL-99"),
    ],
)
def test_invalid_inputs_return_validation_error(query, top_k, policy_id):
    out = search_hr_policies_raw(query=query, top_k=top_k, policy_id=policy_id)
    assert out["status"] == "error"
    assert out["tool"] == "search_hr_policies_tool"
    assert out["error_type"] == "validation_error"
    assert out["details"]


def test_missing_chroma_dir_returns_clean_error(tmp_path, monkeypatch):
    from src.tools import vector_tool

    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(vector_tool, "_COLLECTION", None)
    monkeypatch.setattr(vector_tool, "CHROMA_DIR", str(missing_dir))

    out = search_hr_policies_raw(query="overtime burnout policy", top_k=2)
    assert out["status"] == "error"
    assert out["error_type"] == "vector_db_unavailable"
    assert not missing_dir.exists()


def test_langchain_tool_invoke():
    assert search_hr_policies_tool.name == "search_hr_policies_tool"
    out = search_hr_policies_tool.invoke({"query": "overtime burnout", "top_k": 2})

    assert out["status"] == "ok"
    assert out["total_results"] == 2
    assert out["results"][0]["policy_id"] == "POL-02"
