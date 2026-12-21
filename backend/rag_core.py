"""Retrieval path of /ask, extracted from main.py without behavior change.

Steps: embed question -> pgvector candidate query (optional category filter) ->
cross-encoder rerank -> sort by score (desc) -> keep score > threshold -> top_k.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

RELEVANCE_THRESHOLD = 0.0
CANDIDATE_LIMIT = 15
FINAL_TOP_K = 3
RERANKER_MODEL = "mixedbread-ai/mxbai-rerank-xsmall-v1"


def load_reranker():
    """Load the reranker in float32: the checkpoint is float16, which is ~17x slower on CPU."""
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, model_kwargs={"dtype": torch.float32})


@dataclass
class RetrievalResult:
    # Number of candidate rows returned by the database before reranking.
    # 0 means the search found nothing (main.py answers with the "could not find" message).
    candidate_count: int
    # Reranked chunks above the threshold, best first, at most top_k. Each has id, title, content, score.
    chunks: list = field(default_factory=list)


def retrieve(question: str, category: Optional[str], conn, embedding_model, reranker_model,
             threshold: float = RELEVANCE_THRESHOLD, top_k: int = FINAL_TOP_K) -> RetrievalResult:
    # Step A: question -> vector
    query_vector = embedding_model.encode(question).tolist()

    # Step B: candidate search (same SQL conditions as the original /ask endpoint)
    cur = conn.cursor()
    try:
        if category and category.strip() != "":
            cur.execute(
                """
                SELECT id, document_title, content
                FROM document_chunks
                WHERE category = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 15;
                """,
                (category, str(query_vector))
            )
        else:
            cur.execute(
                """
                SELECT id, document_title, content
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT 15;
                """,
                (str(query_vector),)
            )
        rows = cur.fetchall()
    finally:
        cur.close()

    if not rows:
        return RetrievalResult(candidate_count=0, chunks=[])

    # Step C: cross-encoder reranking
    sentence_pairs = [[question, row[2]] for row in rows]
    scores = reranker_model.predict(sentence_pairs)

    scored = []
    for i in range(len(rows)):
        scored.append({
            "id": rows[i][0],
            "title": rows[i][1],
            "content": rows[i][2],
            "score": float(scores[i]),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)

    final = [res for res in scored if res["score"] > threshold][:top_k]
    return RetrievalResult(candidate_count=len(rows), chunks=final)
