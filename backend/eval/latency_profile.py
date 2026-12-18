"""Offline per-stage retrieval latency profiler (no LLM calls, read-only on rag_eval).

Reuses rag_core.retrieve and wraps its collaborators (embedding model, DB connection, reranker)
with timing proxies, so embed / DB / rerank are measured inside the real retrieval path.
No network or LLM code path is exercised.

Run from backend/ with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1:
    python -m eval.latency_profile [--questions 5] [--runs 3] [--out PATH]
"""
import argparse
import csv
import ctypes
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_T_BACKEND_IMPORTS = time.perf_counter()
from eval.db_guard import connect_eval_db  # noqa: E402
from rag_core import retrieve  # noqa: E402
_BACKEND_IMPORTS_MS = round((time.perf_counter() - _T_BACKEND_IMPORTS) * 1000.0, 1)

EXCLUDED_IDS = {"answerable-10399"}
QUESTIONS_CSV = REPO_ROOT / "docs" / "evaluation" / "questions_batch1.csv"
DEFAULT_OUT = REPO_ROOT / "target" / "eval" / "latency_profile.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "mixedbread-ai/mxbai-rerank-xsmall-v1"
_VECTOR_LITERAL = re.compile(r"'\[[^\]]*\]'::vector")


def redact_vector(text):
    return _VECTOR_LITERAL.sub("'<vector>'::vector", text)


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def rss_mb():
    try:
        info = _ProcessMemoryCounters()
        info.cb = ctypes.sizeof(info)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(info), info.cb)
        return round(info.WorkingSetSize / (1024.0 * 1024.0), 1) if ok else None
    except Exception:
        return None


def memory_snapshot():
    snap = {"rss_mb": rss_mb()}
    try:
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        snap["free_ram_mb"] = round(st.ullAvailPhys / (1024.0 * 1024.0), 1)
        snap["total_ram_mb"] = round(st.ullTotalPhys / (1024.0 * 1024.0), 1)
        snap["ram_load_pct"] = int(st.dwMemoryLoad)
    except Exception:
        pass
    return snap


class _Timer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.embed_ms = 0.0
        self.db_ms = 0.0
        self.rerank_ms = 0.0
        self.last_sql = None
        self.last_params = None


class _TimedCursor:
    def __init__(self, cursor, timer):
        self._cur = cursor
        self._timer = timer

    def execute(self, sql, params=None):
        self._timer.last_sql = sql
        self._timer.last_params = params
        t0 = time.perf_counter()
        try:
            if params is None:
                return self._cur.execute(sql)
            return self._cur.execute(sql, params)
        finally:
            self._timer.db_ms += (time.perf_counter() - t0) * 1000.0

    def fetchall(self):
        t0 = time.perf_counter()
        try:
            return self._cur.fetchall()
        finally:
            self._timer.db_ms += (time.perf_counter() - t0) * 1000.0

    def close(self):
        return self._cur.close()

    def __getattr__(self, name):
        return getattr(self._cur, name)


class _TimedConnection:
    def __init__(self, conn, timer):
        self._conn = conn
        self._timer = timer

    def cursor(self):
        return _TimedCursor(self._conn.cursor(), self._timer)

    def __getattr__(self, name):
        return getattr(self._conn, name)


class _TimedEmbedding:
    def __init__(self, model, timer):
        self._model = model
        self._timer = timer

    def encode(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return self._model.encode(*args, **kwargs)
        finally:
            self._timer.embed_ms += (time.perf_counter() - t0) * 1000.0


class _TimedReranker:
    def __init__(self, model, timer):
        self._model = model
        self._timer = timer

    def predict(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return self._model.predict(*args, **kwargs)
        finally:
            self._timer.rerank_ms += (time.perf_counter() - t0) * 1000.0


def pick_dev_questions(path, count):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dev = [r for r in rows if r.get("split") == "dev" and r["id"] not in EXCLUDED_IDS]
    if count >= len(dev) or count <= 1:
        return dev[:count]
    # Evenly spaced across the dev split (deterministic).
    indexes = [k * (len(dev) - 1) // (count - 1) for k in range(count)]
    return [dev[i] for i in indexes]


def summarize(values):
    if not values:
        return {}
    return {
        "n": len(values),
        "p50": round(statistics.median(values), 1),
        "min": round(min(values), 1),
        "max": round(max(values), 1),
        "mean": round(statistics.fmean(values), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Offline per-stage retrieval latency profiler")
    parser.add_argument("--questions", type=int, default=5, help="number of dev questions (default 5)")
    parser.add_argument("--runs", type=int, default=3, help="measured runs per question (default 3)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON output path")
    args = parser.parse_args()

    questions = pick_dev_questions(QUESTIONS_CSV, args.questions)
    print(f"dev questions: {len(questions)} (split=dev, excluded={sorted(EXCLUDED_IDS)})", flush=True)
    for q in questions:
        print(f"  {q['id']} [{q['type']}] {q['question']}", flush=True)

    mem_before = memory_snapshot()
    print(f"before imports: {mem_before}", flush=True)

    t0 = time.perf_counter()
    from sentence_transformers import CrossEncoder, SentenceTransformer
    import_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    import torch
    torch_info = {
        "torch": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "cuda_available": torch.cuda.is_available(),
    }
    print(f"import sentence_transformers: {import_ms} ms; torch={torch_info}", flush=True)

    t0 = time.perf_counter()
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    embedding_load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    t0 = time.perf_counter()
    reranker_model = CrossEncoder(RERANKER_MODEL)
    reranker_load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    model_load_ms = round(embedding_load_ms + reranker_load_ms, 1)
    mem_after_load = memory_snapshot()
    print(f"model load: total={model_load_ms} ms (embedding={embedding_load_ms}, "
          f"reranker={reranker_load_ms}); mem={mem_after_load}", flush=True)

    conn = connect_eval_db()
    conn.set_session(readonly=True, autocommit=True)
    cur = conn.cursor()
    cur.execute("SELECT current_database()")
    dbname = cur.fetchone()[0]
    cur.close()
    print(f"database: {dbname} (read-only)", flush=True)

    timer = _Timer()
    timed_conn = _TimedConnection(conn, timer)
    timed_embedding = _TimedEmbedding(embedding_model, timer)
    timed_reranker = _TimedReranker(reranker_model, timer)

    # Warm-up run (discarded).
    timer.reset()
    t0 = time.perf_counter()
    warm_res = retrieve(questions[0]["question"], None, timed_conn, timed_embedding, timed_reranker)
    warmup = {
        "question_id": questions[0]["id"],
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "embed_ms": round(timer.embed_ms, 1),
        "db_ms": round(timer.db_ms, 1),
        "rerank_ms": round(timer.rerank_ms, 1),
        "candidate_count": warm_res.candidate_count,
        "kept": len(warm_res.chunks),
    }
    print(f"warm-up: {warmup}", flush=True)

    samples = []
    rss_series = [rss_mb()]
    for run_idx in range(1, args.runs + 1):
        for q in questions:
            timer.reset()
            t0 = time.perf_counter()
            res = retrieve(q["question"], None, timed_conn, timed_embedding, timed_reranker)
            total_ms = (time.perf_counter() - t0) * 1000.0
            sample = {
                "run": run_idx,
                "id": q["id"],
                "type": q.get("type"),
                "question": q["question"],
                "total_ms": round(total_ms, 1),
                "embed_ms": round(timer.embed_ms, 1),
                "db_ms": round(timer.db_ms, 1),
                "rerank_ms": round(timer.rerank_ms, 1),
                "candidate_count": res.candidate_count,
                "kept": len(res.chunks),
                "rss_mb": rss_mb(),
            }
            samples.append(sample)
            rss_series.append(sample["rss_mb"])
            print(f"run {run_idx} {q['id']}: total={sample['total_ms']} embed={sample['embed_ms']} "
                  f"db={sample['db_ms']} rerank={sample['rerank_ms']} cand={sample['candidate_count']} "
                  f"kept={sample['kept']} rss={sample['rss_mb']}MB", flush=True)

    mem_after_runs = memory_snapshot()

    # EXPLAIN (ANALYZE, BUFFERS) on the exact SQL last executed by rag_core.retrieve (no category).
    explain_sql = timer.last_sql.strip().rstrip(";")
    params = timer.last_params
    cur = conn.cursor()
    cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + explain_sql, params)
    plan_lines = [redact_vector(row[0]) for row in cur.fetchall()]
    cur.execute(
        "SELECT indexname, indexdef FROM pg_indexes "
        "WHERE tablename = 'document_chunks' ORDER BY indexname"
    )
    indexes = [{"name": row[0], "definition": row[1]} for row in cur.fetchall()]
    settings = {}
    for name in ("shared_buffers", "work_mem", "hnsw.ef_search"):
        cur.execute(f"SHOW {name}")
        settings[name] = cur.fetchone()[0]
    cur.close()
    conn.close()

    summary = {
        stage: summarize([s[stage] for s in samples])
        for stage in ("total_ms", "embed_ms", "db_ms", "rerank_ms")
    }
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "questions_csv": str(QUESTIONS_CSV.relative_to(REPO_ROOT)),
        "questions": [{"id": q["id"], "type": q["type"], "question": q["question"]} for q in questions],
        "runs": args.runs,
        "warmup": warmup,
        "import_ms": {"backend_modules": _BACKEND_IMPORTS_MS, "sentence_transformers": import_ms},
        "model_load_ms": {
            "total": model_load_ms,
            "embedding": embedding_load_ms,
            "reranker": reranker_load_ms,
        },
        "torch": torch_info,
        "memory": {
            "before_imports": mem_before,
            "after_model_load": mem_after_load,
            "after_runs": mem_after_runs,
            "rss_mb_series": rss_series,
        },
        "samples": samples,
        "summary": summary,
        "explain": {
            "sql": explain_sql,
            "plan": plan_lines,
            "settings": settings,
            "indexes": indexes,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nper-run samples (ms):", flush=True)
    print(f"{'run':>3} {'id':<18} {'total':>9} {'embed':>8} {'db':>8} {'rerank':>9} "
          f"{'cand':>4} {'kept':>4} {'rss_mb':>7}")
    for s in samples:
        print(f"{s['run']:>3} {s['id']:<18} {s['total_ms']:>9.1f} {s['embed_ms']:>8.1f} "
              f"{s['db_ms']:>8.1f} {s['rerank_ms']:>9.1f} {s['candidate_count']:>4} "
              f"{s['kept']:>4} {str(s['rss_mb']):>7}")
    print("\nsummary (ms):", flush=True)
    for stage, st in summary.items():
        print(f"  {stage:<10} n={st['n']} p50={st['p50']} min={st['min']} "
              f"max={st['max']} mean={st['mean']}")
    print("\nEXPLAIN (ANALYZE, BUFFERS):", flush=True)
    for line in plan_lines:
        print("  " + line)
    print("\nsettings:", json.dumps(settings, ensure_ascii=False))
    print("indexes:", flush=True)
    for idx in indexes:
        print(f"  {idx['name']}: {idx['definition']}")
    print(f"\nsaved: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
