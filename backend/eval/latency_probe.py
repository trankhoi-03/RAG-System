"""Latency probe for the /ask path (read-only on rag_eval).

Per question, measures in milliseconds: query embedding, pgvector HNSW query, reranking of the
15 candidate pairs, and the LLM call. Retrieval stages run twice (pass 1 = cold, pass 2 = warm).
The LLM call uses the OpenAI SDK with max_retries=0 and timeout=120 so SDK retries cannot hide
waits. Every LLM response's x-ratelimit-* headers are appended to target/eval/ratelimit_log.jsonl.

Budget: at most MAX_LLM_CALLS calls to the answer model in total.

Run from backend/:  python -m eval.latency_probe
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from eval.build_questions import (GEN_MODEL, MIN_CHUNK_CHARS, answerable_prompt, messages,
                                  parse_json, check_question, sample_answerable)
from eval.db_guard import connect_eval_db
from eval.groq_client import RATELIMIT_LOG, GroqClient, _api_key

ANSWER_MODEL = "qwen/qwen3.8-27b"
MAX_LLM_CALLS = 6
N_CACHED = 3
SLOW_CALL_S = 10.0
TOP_K = 15
BASE_URL = "https://api.groq.com/openai/v1"

ABSENT_QUESTIONS = [
    "Who founded the Quorrington Bridge Company in 1903?",
    "What is the wingspan of the Vardoer Glider Mk III?",
    "Which river flows through the Thuxton Valley in Oxfordshire?",
]

SYSTEM_TEMPLATE = (
    "You are a helpful corporate assistant. Answer the user's question using ONLY "
    "the provided Context below. If the Context doesn't contain the answer, "
    "state exactly: 'I don't have enough information to answer that.' Do not guess."
    "\n\nContext:\n{context}"
)


def ms(t0, t1):
    return round((t1 - t0) * 1000.0, 1)


def log_ratelimit(record):
    RATELIMIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RATELIMIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cached_questions(by_title, titles):
    """First N_CACHED kept answerable questions from responses already in the cache (no network)."""
    _ans_titles, ans_sample = sample_answerable(by_title, titles)
    client = GroqClient(model=GEN_MODEL, offline=True)
    picked = []
    for title, (cid, _tt, content) in ans_sample:
        msgs = messages(answerable_prompt(title, content))
        if not client.is_cached(msgs):
            continue
        text, _key, _cached = client.chat(msgs, temperature=0.0)
        obj = parse_json(text)
        if not isinstance(obj, dict) or obj.get("answerable_from_passage") is not True:
            continue
        q = str(obj.get("question", "")).strip()
        if check_question(q) is None:
            picked.append((q, title))
        if len(picked) == N_CACHED:
            break
    return picked


def llm_call(client, question, sources, variant_kwargs, label):
    context = "\n\n".join(f"Source ({s['title']}):\n{s['content']}" for s in sources)
    t0 = time.perf_counter()
    entry = {"label": label, "model": ANSWER_MODEL, "variant": variant_kwargs}
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=ANSWER_MODEL,
            messages=[{"role": "system", "content": SYSTEM_TEMPLATE.format(context=context)},
                      {"role": "user", "content": question}],
            temperature=0.0,
            **variant_kwargs,
        )
        t1 = time.perf_counter()
        completion = raw.parse()
        entry.update(status=raw.status_code, error=None)
        usage = completion.usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
        entry["usage"] = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                          "total_tokens": usage.total_tokens, "reasoning_tokens": reasoning}
        entry["answer"] = completion.choices[0].message.content
        headers = {k.lower(): v for k, v in raw.headers.items() if k.lower().startswith("x-ratelimit-")}
    except Exception as exc:  # SDK error: status and message only, no retry
        t1 = time.perf_counter()
        resp = getattr(exc, "response", None)
        entry.update(status=getattr(resp, "status_code", None), error=f"{type(exc).__name__}: {exc}")
        headers = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit-")} \
            if resp is not None else {}
    entry["llm_ms"] = ms(t0, t1)
    entry["headers"] = headers
    entry["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log_ratelimit(entry)
    return entry


def main():
    print("loading models (not timed; mirrors app startup)...")
    from sentence_transformers import CrossEncoder, SentenceTransformer
    t0 = time.perf_counter()
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker_model = CrossEncoder("mixedbread-ai/mxbai-rerank-xsmall-v1")
    print(f"model load: {ms(t0, time.perf_counter())} ms")

    conn = connect_eval_db()
    conn.set_session(readonly=True, autocommit=True)
    cur = conn.cursor()
    print(f"database: {conn.get_dsn_parameters().get('dbname')} (read-only)")
    cur.execute("SELECT id, document_title, content FROM document_chunks "
                "WHERE length(content) >= %s ORDER BY id", (MIN_CHUNK_CHARS,))
    by_title = {}
    for row in cur.fetchall():
        by_title.setdefault(row[1], []).append(row)
    titles = sorted(by_title)

    cached = cached_questions(by_title, titles)
    questions = [("cached", q) for q, _t in cached] + [("absent", q) for q in ABSENT_QUESTIONS]
    print(f"questions: {len(questions)} ({len(cached)} cached-answerable, {len(ABSENT_QUESTIONS)} absent)")

    llm = OpenAI(api_key=_api_key(), base_url=BASE_URL, max_retries=0, timeout=120)
    llm_budget = MAX_LLM_CALLS
    rows, llm_entries = [], []
    for idx, (kind, question) in enumerate(questions, 1):
        passes = []
        for p in (1, 2):
            t0 = time.perf_counter()
            vec = embedding_model.encode(question).tolist()
            t1 = time.perf_counter()
            cur.execute(
                "SELECT document_title, content FROM document_chunks "
                "ORDER BY embedding <=> %s::vector LIMIT %s;",
                (str(vec), TOP_K),
            )
            results = cur.fetchall()
            t2 = time.perf_counter()
            pairs = [[question, row[1]] for row in results]
            scores = reranker_model.predict(pairs)
            t3 = time.perf_counter()
            passes.append({"embed": ms(t0, t1), "db": ms(t1, t2), "rerank": ms(t2, t3),
                           "scored": sorted(
                               ({"title": results[i][0], "content": results[i][1], "score": float(scores[i])}
                                for i in range(len(results))),
                               key=lambda x: x["score"], reverse=True)})
        top3 = [s for s in passes[1]["scored"] if s["score"] > 0.0][:3]
        row = {"q": idx, "kind": kind, "question": question,
               "cold": {k: passes[0][k] for k in ("embed", "db", "rerank")},
               "warm": {k: passes[1][k] for k in ("embed", "db", "rerank")},
               "llm_ms": None, "llm_status": None, "llm_usage": None, "llm_error": None}
        if kind == "cached" and llm_budget > 0:
            entry = llm_call(llm, question, top3, {}, f"Q{idx} baseline")
            llm_budget -= 1
            llm_entries.append(entry)
            row.update(llm_ms=entry["llm_ms"], llm_status=entry["status"], llm_usage=entry.get("usage"),
                       llm_error=entry["error"])
            if entry["llm_ms"] > SLOW_CALL_S * 1000:
                print(f"Q{idx} SLOW LLM CALL {entry['llm_ms']} ms; usage={entry.get('usage')}; "
                      f"headers={entry['headers']}")
            if idx == 1 and llm_budget > 0:
                var = llm_call(llm, question, top3, {"reasoning_effort": "none"},
                               "Q1 variant reasoning_effort=none")
                llm_budget -= 1
                llm_entries.append(var)
                print(f"variant reasoning_effort=none: status={var['status']} ms={var['llm_ms']} "
                      f"error={var['error']} usage={var.get('usage')} answer={var.get('answer')!r}")
        rows.append(row)

    print("\nper-stage times (ms); cold = pass 1, warm = pass 2")
    print(f"{'Q':>2} {'kind':<7} {'embed c/w':>13} {'db c/w':>13} {'rerank c/w':>13} {'llm':>9} {'status':>6}")
    for r in rows:
        c, w = r["cold"], r["warm"]
        llm_txt = f"{r['llm_ms']:.0f}" if r["llm_ms"] is not None else "-"
        print(f"{r['q']:>2} {r['kind']:<7} {c['embed']:>6.1f}/{w['embed']:<6.1f} "
              f"{c['db']:>6.1f}/{w['db']:<6.1f} {c['rerank']:>6.1f}/{w['rerank']:<6.1f} "
              f"{llm_txt:>9} {str(r['llm_status'] or '-'):>6}")
    print(f"\nLLM calls made: {MAX_LLM_CALLS - llm_budget} of {MAX_LLM_CALLS}")
    for e in llm_entries:
        print(json.dumps({k: e.get(k) for k in ("label", "status", "llm_ms", "error", "usage", "headers")},
                         ensure_ascii=False))
    conn.close()


if __name__ == "__main__":
    sys.exit(main())
