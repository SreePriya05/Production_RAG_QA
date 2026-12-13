import json
from pathlib import Path

import pytest

import qa_engine
from generate_dataset import ROLES
from qa_engine import REFUSAL, QAEngine
from rag_pipeline import Index, chunks, permissions


@pytest.fixture(scope="module")
def index():
    return Index()


def test_structure():
    rows = list(chunks())
    assert len({r["doc_id"] for r in rows}) >= 30
    for ext in ["pdf", "md", "docx", "txt"]:
        subset = [r for r in rows if r["source_file"].endswith("." + ext)]
        assert any("Review cycle" in r["text"] for r in subset)
        assert all(" > " in r["heading_path"] for r in subset)


def test_default_deny(tmp_path):
    for bad in [None, "intern", [], ["intern", "made_up"]]:
        assert not permissions({"allowed_roles": bad})
    (tmp_path / "doc.md").write_text("secret")
    manifest = tmp_path / "meta.json"
    manifest.write_text("{}")
    assert not list(chunks(tmp_path, manifest))


@pytest.mark.parametrize("role", ROLES + ["unknown"])
def test_access(index, role):
    rows, _ = index.view(role)
    acl = json.loads(Path("data/metadata.json").read_text())
    assert all(role in acl[r["source_file"]]["allowed_roles"] for r in rows.values())
    for h in index.search("Q3 revenue", role):
        assert h["chunk_id"] in rows
        assert set(h) >= {"keyword", "semantic", "rrf"}


def test_prompt_boundary(index, monkeypatch, tmp_path):
    calls = []

    def spy(prompt):
        calls.append(prompt)
        return {"chunk_id": "finance_q3:1", "quote": "Q3 revenue was $12.5 million."}

    monkeypatch.setattr(qa_engine, "select_cohere", spy)
    eng = QAEngine(index, "cohere", tmp_path)
    ans = eng.ask("What was Q3 revenue?", "intern")
    assert ans["answer"] == REFUSAL and not ans["citations"]
    assert calls and "finance_q3" not in str(calls) and "$12.5" not in str(calls)
    assert eng.ask("What was Q3 revenue?", "finance_manager")["grounded"]
    monkeypatch.setattr(
        qa_engine,
        "select_cohere",
        lambda _: {"chunk_id": "finance_q3:1", "quote": "$99"},
    )
    assert not eng.ask("What was Q3 revenue?", "finance_manager")["grounded"]


def test_meal_regression(index, tmp_path):
    engine = QAEngine(index, logs=tmp_path)
    ans = engine.ask("What is the daily meal limit when travelling?", "employee")
    assert "$75" in ans["answer"] and ans["citations"][0]["doc_id"] == "hr_travel"
    assert not engine.ask("What is the weekly meal limit?", "employee")["grounded"]
    assert len(list(tmp_path.glob("*.json"))) == 2
