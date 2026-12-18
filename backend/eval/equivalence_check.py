"""Equivalence check: original /ask retrieval (HEAD main.py logic) vs rag_core.retrieve, on rag_eval.

Read-only. Run from backend/:  python -m eval.equivalence_check
The "old" copy below is the HEAD main.py retrieval logic verbatim, except that the SELECT also
returns id so ids can be compared. That is the only deviation; it does not change row order.
"""
import sys
import time

from sentence_transformers import CrossEncoder, SentenceTransformer

from eval.db_guard import connect_eval_db
from rag_core import retrieve

QUESTIONS = [
    "What is the capital of France?",
    "Who wrote Pride and Prejudice?",
    "What is the winning score of the 1987 Tanzanian national chess championship?",
    "How do vaccines train the immune system?",
    "What is the Quorrington Bridge Company?",
    "What is the wingspan of the Vardoer Glider Mk III?",
    "Which river flows through the Thuxton Valley in Oxfordshire?",
    "When did the Roman Empire fall in the West?",
    "What is photosynthesis?",
    "Who was the first President of the United States?",
]


def old_retrieval(question, category, conn, embedding_model, reranker_model):
    """HEAD main.py steps A-C + threshold/top-3, copied. Returns (candidate_count, final_chunks)."""
    query_vector = embedding_model.encode(question).tolist()
    cur = conn.cursor()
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
    initial_results = cur.fetchall()
    cur.close()
    if not initial_results:
        return 0, []
    sentence_pairs = [[question, row[2]] for row in initial_results]
    scores = reranker_model.predict(sentence_pairs)
    scored_results = []
    for i in range(len(initial_results)):
        scored_results.append({
            "id": initial_results[i][0],
            "title": initial_results[i][1],
            "content": initial_results[i][2],
            "score": float(scores[i])
        })
    scored_results.sort(key=lambda x: x["score"], reverse=True)
    RELEVANCE_THRESHOLD = 0.0
    final_chunks = [res for res in scored_results if res["score"] > RELEVANCE_THRESHOLD][:3]
    return len(initial_results), final_chunks


def main():
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker_model = CrossEncoder("mixedbread-ai/mxbai-rerank-xsmall-v1")
    conn = connect_eval_db()
    conn.set_session(readonly=True, autocommit=True)

    all_match = True
    for q in QUESTIONS:
        t0 = time.perf_counter()
        old_count, old_final = old_retrieval(q, None, conn, embedding_model, reranker_model)
        t1 = time.perf_counter()
        new = retrieve(q, None, conn, embedding_model, reranker_model)
        t2 = time.perf_counter()

        old_key = [(c["id"], c["title"], c["content"], c["score"]) for c in old_final]
        new_key = [(c["id"], c["title"], c["content"], c["score"]) for c in new.chunks]
        same = old_count == new.candidate_count and old_key == new_key
        all_match &= same
        ids_old = [c[0] for c in old_key]
        ids_new = [c[0] for c in new_key]
        print(f"{'MATCH' if same else 'DIFF '} count old={old_count} new={new.candidate_count} "
              f"final ids old={ids_old} new={ids_new} "
              f"scores old={[round(c[3], 6) for c in old_key]} new={[round(c[3], 6) for c in new_key]} "
              f"(old {t1 - t0:.1f}s, new {t2 - t1:.1f}s) :: {q}", flush=True)

    conn.close()
    print("ALL MATCH" if all_match else "MISMATCH FOUND")
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
