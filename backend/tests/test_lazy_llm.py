"""The app must import without GROQ_API_KEY, and LLM-dependent requests must fail with a clear 503."""
import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient


@pytest.fixture
def main_module(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sys.modules.pop("main", None)
    module = importlib.import_module("main")
    monkeypatch.setattr(module, "LLM_API_KEY", None)
    monkeypatch.setattr(module, "_llm_client", None)
    return module


def test_app_imports_without_groq_key(main_module):
    assert main_module.app is not None
    assert main_module._llm_client is None  # no client is created at import time


def test_get_llm_client_raises_503_without_key(main_module):
    with pytest.raises(HTTPException) as exc:
        main_module.get_llm_client()
    assert exc.value.status_code == 503
    assert "GROQ_API_KEY" in exc.value.detail


def test_ask_returns_503_when_llm_needed_but_key_missing(main_module, monkeypatch):
    # Stub everything except the LLM step: embedding, DB, reranker.
    class FakeVector:
        def tolist(self):
            return [0.0] * 384

    monkeypatch.setattr(main_module, "embedding_model",
                        SimpleNamespace(encode=lambda q: FakeVector()))
    monkeypatch.setattr(main_module, "reranker_model",
                        SimpleNamespace(predict=lambda pairs: [0.9] * len(pairs)))

    class FakeCursor:
        def execute(self, *a, **k): pass
        def fetchall(self): return [(1, "Title", "Some passage text.")]
        def close(self): pass

    class FakeConn:
        def cursor(self): return FakeCursor()
        def close(self): pass

    monkeypatch.setattr(main_module.psycopg2, "connect", lambda **kw: FakeConn())

    client = TestClient(main_module.app)  # no `with`, so startup (model loading) is skipped
    response = client.post("/ask", json={"question": "What is the passage about?"})

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_retrieve_sql_selects_id_title_content():
    from rag_core import retrieve

    executed = []

    class RecordingCursor:
        def execute(self, sql, params):
            executed.append(sql)

        def fetchall(self):
            return []

        def close(self):
            pass

    class RecordingConn:
        def cursor(self):
            return RecordingCursor()

    class FakeVector(list):
        def tolist(self):
            return list(self)

    class FakeEmbedding:
        def encode(self, text):
            return FakeVector([0.1, 0.2, 0.3])

    class FakeReranker:
        def predict(self, pairs):
            return []

    retrieve("q", None, RecordingConn(), FakeEmbedding(), FakeReranker())
    sql = executed[0]
    assert "id" in sql
    assert "document_title" in sql
    assert "content" in sql
