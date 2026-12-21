"""Offline tests for rag_core.retrieve: no network, no API key, no real models or database."""
from rag_core import CANDIDATE_LIMIT, FINAL_TOP_K, RELEVANCE_THRESHOLD, retrieve


class FakeEmbedding:
    def encode(self, text):
        return _Vec([0.1, 0.2, 0.3])


class _Vec(list):
    def tolist(self):
        return list(self)


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def predict(self, pairs):
        self.pairs = pairs
        return self.scores


class FakeCursor:
    def __init__(self, rows, log):
        self.rows = rows
        self.log = log

    def execute(self, sql, params):
        self.log.append((sql, params))

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class FakeConn:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def cursor(self):
        return FakeCursor(self.rows, self.executed)


ROWS = [  # (id, title, content)
    (1, "Alpha", "alpha text"),
    (2, "Beta", "beta text"),
    (3, "Gamma", "gamma text"),
    (4, "Delta", "delta text"),
    (5, "Epsilon", "epsilon text"),
]


def test_empty_candidates_returns_zero_count_and_skips_rerank():
    reranker = FakeReranker([])
    result = retrieve("q", None, FakeConn([]), FakeEmbedding(), reranker)
    assert result.candidate_count == 0
    assert result.chunks == []
    assert reranker.pairs is None  # no rerank call when nothing was found


def test_sorted_desc_threshold_and_top_k():
    reranker = FakeReranker([0.5, -0.1, 0.9, 0.2, 0.7])
    result = retrieve("q", None, FakeConn(ROWS), FakeEmbedding(), reranker)
    assert result.candidate_count == 5
    assert [c["id"] for c in result.chunks] == [3, 5, 1]  # 0.9, 0.7, 0.5; 0.2 dropped by top_k=3
    assert [c["score"] for c in result.chunks] == [0.9, 0.7, 0.5]
    assert result.chunks[0] == {"id": 3, "title": "Gamma", "content": "gamma text", "score": 0.9}


def test_threshold_drops_non_positive_scores():
    reranker = FakeReranker([0.0, -0.3, 0.0, -0.01, 0.4])
    result = retrieve("q", None, FakeConn(ROWS), FakeEmbedding(), reranker)
    assert result.candidate_count == 5
    assert [c["id"] for c in result.chunks] == [5]  # only 0.4 is strictly > 0.0


def test_all_below_threshold_gives_count_but_no_chunks():
    reranker = FakeReranker([-1.0, -2.0, -0.5, -0.1, -0.9])
    result = retrieve("q", None, FakeConn(ROWS), FakeEmbedding(), reranker)
    assert result.candidate_count == 5
    assert result.chunks == []


def test_rerank_pairs_use_question_and_content():
    reranker = FakeReranker([0.1, 0.2, 0.3, 0.4, 0.5])
    retrieve("What is X?", None, FakeConn(ROWS), FakeEmbedding(), reranker)
    assert reranker.pairs == [["What is X?", c] for _id, _t, c in ROWS]


def test_no_category_uses_unfiltered_sql_with_limit_15():
    conn = FakeConn(ROWS)
    retrieve("q", None, conn, FakeEmbedding(), FakeReranker([0.1] * 5))
    sql, params = conn.executed[0]
    assert "WHERE" not in sql
    assert f"LIMIT {CANDIDATE_LIMIT}" in sql
    assert params == ("[0.1, 0.2, 0.3]",)


def test_blank_category_is_treated_as_no_category():
    conn = FakeConn(ROWS)
    retrieve("q", "   ", conn, FakeEmbedding(), FakeReranker([0.1] * 5))
    sql, _params = conn.executed[0]
    assert "WHERE" not in sql


def test_category_filters_sql_and_passes_value():
    conn = FakeConn(ROWS)
    retrieve("q", "HR", conn, FakeEmbedding(), FakeReranker([0.1] * 5))
    sql, params = conn.executed[0]
    assert "WHERE category = %s" in sql
    assert params == ("HR", "[0.1, 0.2, 0.3]")


def test_defaults_match_original_constants():
    assert RELEVANCE_THRESHOLD == 0.0
    assert FINAL_TOP_K == 3
    assert CANDIDATE_LIMIT == 15
