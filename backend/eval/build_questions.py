"""Phase B1: build the candidate question set from rag_eval.

Read-only on the database (connect_eval_db + readonly session). Generation uses the
throttled, cached Groq client in groq_client.py. If the LLM fails after its retries,
GroqAbort stops the run and no outputs are written.

Stages: --stage answerable | unanswerable | all   (default all)
--offline: use only cached LLM responses; a needed response that is not cached is an error.

Run from backend/:  python -m eval.build_questions --stage answerable --offline
"""
import argparse
import csv
import difflib
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval.db_guard import connect_eval_db
from eval.groq_client import GroqAbort, GroqClient

GEN_MODEL = "openai/gpt-oss-120b"   # largest chat model on Groq that is not llama-3.1-8b-instant
PROMPT_VERSION = "gen-v1"
SEED = 42
MIN_CHUNK_CHARS = 300
N_ANSWERABLE = 160
N_ABSENT = 28
N_NEAR_MISS = 12
NEAR_MISS_POOL = 24          # extra random chunks to draw from if some near-miss candidates fail filters
ABSENT_BATCH_SIZE = 8
ABSENT_MAX_BATCHES = 10
GOLD_TEXT_CHARS = 700

FORBIDDEN_PHRASES = ["the passage", "the text", "the article", "according to"]
QUESTION_WORDS = {"what", "who", "whom", "whose", "which", "when", "where", "why", "how",
                  "in", "on", "at", "is", "was", "are", "were", "did", "does", "do", "the", "a", "an"}
LETTER_GROUPS = ["M, N", "O, P", "Q, R", "S, T", "U, V, W", "X, Y, Z"]

DOCS_DIR = Path(__file__).resolve().parents[2] / "docs" / "evaluation"
OUTPUTS = {
    "batch1": ("questions_batch1.csv", "questions_batch1.jsonl"),   # --offline --allow-partial (cached answerable only)
    "answerable": ("questions_candidates_answerable.csv", "questions_generation_answerable.jsonl"),
    "unanswerable": ("questions_candidates_unanswerable.csv", "questions_generation_unanswerable.jsonl"),
    "all": ("questions_candidates.csv", "questions_generation.jsonl"),
}

TOKEN_RE = re.compile(r"[a-z0-9]+")

SYSTEM_PROMPT = "You write evaluation data for a question-answering system. Reply with only a JSON object, no commentary."


def answerable_prompt(title, content):
    return f"""Read the passage below, taken from the Wikipedia article "{title}", and write one question that the passage answers.

Rules:
- Name the entity the question is about explicitly (for example "Marie Curie", not "she" or "the scientist").
- Write the question in your own words. Do not copy any span of more than four words from the passage.
- Do not use the words "passage", "text", "article" or "according to".
- The question must be 20 to 200 characters.
- Set answerable_from_passage to true only if the passage by itself contains the answer.

Return JSON: {{"question": string, "reference_answer": string (short, taken from the passage), "answerable_from_passage": boolean}}

Passage:
\"\"\"
{content}
\"\"\""""


def absent_prompt(batch_index, letters):
    return f"""Batch {batch_index}. Propose {ABSENT_BATCH_SIZE} factual questions about encyclopedic topics. Each topic must be a Wikipedia article whose title starts with one of these letters: {letters}.

Rules:
- Pick topics from varied fields (for example science, geography, sport, music, law, biology, transport). Do not pick topics that start with A to L.
- Each question must name its topic explicitly and be answerable from general knowledge.
- Do not use the words "passage", "text", "article" or "according to".
- Each question must be 20 to 200 characters.

Return JSON: {{"items": [{{"topic": "<Wikipedia article title>", "question": "<question>"}}, ...]}}"""


def near_miss_prompt(title, content):
    return f"""Here is a passage from the Wikipedia article "{title}":
\"\"\"
{content}
\"\"\"

Write one question about the main entity of this passage that asks for a specific detail (a number, a date, or a name) that an encyclopedia article on this subject would normally state, but that THIS passage does NOT state.

Rules:
- Name the entity explicitly.
- Do not use the words "passage", "text", "article" or "according to".
- The question must be 20 to 200 characters.

Return JSON: {{"question": string, "best_known_answer": string}}"""


def messages(user_prompt):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


def parse_json(text):
    if not isinstance(text, str):
        return None
    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.S)
    if fence:
        body = fence.group(1).strip()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = body.find(opener), body.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(body[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def check_question(question):
    """Return a drop reason, or None if the question passes the length and phrase filters."""
    if not isinstance(question, str):
        return "not_a_string"
    q = question.strip()
    if len(q) < 20:
        return "too_short"
    if len(q) > 200:
        return "too_long"
    low = q.lower()
    for phrase in FORBIDDEN_PHRASES:
        if phrase in low:
            return f"forbidden_phrase:{phrase}"
    return None


def lexical_overlap(question, chunk):
    q_tokens = TOKEN_RE.findall(question.lower())
    chunk_tokens = set(TOKEN_RE.findall(chunk.lower()))
    if not q_tokens:
        return 0.0
    return sum(t in chunk_tokens for t in q_tokens) / len(q_tokens)


def longest_shared_run(question, chunk):
    """Longest run of consecutive word tokens shared by question and chunk (copying check, reported only)."""
    q = TOKEN_RE.findall(question.lower())
    c = TOKEN_RE.findall(chunk.lower())
    matcher = difflib.SequenceMatcher(None, q, c, autojunk=False)
    return max((block.size for block in matcher.get_matching_blocks()), default=0)


def is_near_duplicate(a, b):
    ta, tb = TOKEN_RE.findall(a.lower()), TOKEN_RE.findall(b.lower())
    union = set(ta) | set(tb)
    if not union:
        return False
    jaccard = len(set(ta) & set(tb)) / len(union)
    ratio = difflib.SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    return jaccard >= 0.75 or ratio >= 0.9


def entity_terms(question, extra=()):
    """Maximal runs of capitalized words in the question (the question word at position 0 is skipped)."""
    tokens = [t.strip("?.,;:!\"'()“”’") for t in question.split()]
    terms, run = [], []
    for i, tok in enumerate(tokens):
        capitalized = bool(tok) and tok[0].isupper() and not (i == 0 and tok.lower() in QUESTION_WORDS)
        if capitalized:
            run.append(tok)
        else:
            if run:
                terms.append(" ".join(run))
            run = []
    if run:
        terms.append(" ".join(run))
    terms = [t for t in terms if len(t) >= 3 and t.lower() not in QUESTION_WORDS]
    for e in extra:
        if e and e not in terms:
            terms.append(e)
    return terms


def corpus_hit(cur, term):
    """Read-only ILIKE check of a literal term against titles and chunk contents."""
    esc = term.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    pattern = f"%{esc}%"
    cur.execute(
        "SELECT 1 FROM document_chunks "
        "WHERE document_title ILIKE %s ESCAPE '!' OR content ILIKE %s ESCAPE '!' LIMIT 1",
        (pattern, pattern),
    )
    return cur.fetchone() is not None


def percentile_summary(values):
    if not values:
        return {"n": 0}
    vals = sorted(values)
    deciles = statistics.quantiles(vals, n=10, method="inclusive") if len(vals) >= 2 else [vals[0]] * 9
    return {"n": len(vals), "p10": round(deciles[0], 3), "median": round(statistics.median(vals), 3),
            "p90": round(deciles[8], 3)}


def split_for(typ, stable_id):
    """Fixed split: parity of sha256(seed-type-id). Independent of set size; never reassigned."""
    digest = hashlib.sha256(f"{SEED}-{typ}-{stable_id}".encode("utf-8")).hexdigest()
    return "dev" if int(digest, 16) % 2 == 0 else "test"


def sample_answerable(by_title, titles):
    rng = random.Random(SEED)
    ans_titles = rng.sample(titles, N_ANSWERABLE)   # uniform over eligible titles, one chunk each
    ans_sample = [(t, rng.choice(by_title[t])) for t in ans_titles]
    return ans_titles, ans_sample


def sample_near_miss_pool(by_title, titles, ans_titles):
    ans_title_set = set(ans_titles)
    nm_titles = [t for t in titles if t not in ans_title_set]
    rng = random.Random(SEED)
    return [rng.choice(by_title[t]) for t in rng.sample(nm_titles, NEAR_MISS_POOL)]


def run_answerable(client, ans_sample, batch=None):
    """Returns (records, kept, drop_counts). Records hold every generated candidate."""
    prompts = [messages(answerable_prompt(t, c)) for t, (_cid, _tt, c) in ans_sample]
    cached = sum(client.is_cached(m) for m in prompts)
    print(f"answerable: {cached}/{len(prompts)} needed responses are cached")
    if client.offline and cached < len(prompts):
        raise GroqAbort(f"offline: {len(prompts) - cached} of {len(prompts)} needed answerable "
                        f"responses are not cached")
    records, kept, drops = [], [], Counter()
    for (title, (cid, _tt, content)), msgs in zip(ans_sample, prompts):
        text, key, from_cache, obj = generate(client, msgs)
        rec = {"type": "answerable", "sid": str(cid), "gold_chunk_id": cid, "gold_title": title,
               "batch": batch, "model": GEN_MODEL, "prompt_version": PROMPT_VERSION, "cache_key": key,
               "from_cache": from_cache, "raw_text": text, "question": None,
               "reference_answer": None, "outcome": None}
        if not isinstance(obj, dict):
            rec["outcome"] = "parse_error"
        elif obj.get("answerable_from_passage") is not True:
            rec["outcome"] = "not_answerable_from_passage"
        else:
            question = str(obj.get("question", "")).strip()
            rec["question"] = question
            rec["reference_answer"] = str(obj.get("reference_answer", "")).strip()
            rec["outcome"] = check_question(question) or "kept"
        if rec["outcome"] == "kept":
            rec["lexical_overlap"] = round(lexical_overlap(rec["question"], content), 4)
            rec["max_shared_run"] = longest_shared_run(rec["question"], content)
            rec["gold_chunk_text"] = content
            kept.append(rec)
        else:
            drops[rec["outcome"]] += 1
        records.append(rec)
    return records, kept, drops


def run_absent(client, cur):
    """Returns (records, kept, drop_counts). Batches continue until N_ABSENT kept or the batch cap."""
    records, kept, drops = [], [], Counter()
    batch = 0
    while len(kept) < N_ABSENT and batch < ABSENT_MAX_BATCHES:
        letters = LETTER_GROUPS[batch % len(LETTER_GROUPS)]
        text, key, from_cache, obj = generate(client, messages(absent_prompt(batch, letters)))
        items = obj.get("items") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            items = []
            records.append({"type": "absent", "sid": f"b{batch}-parse", "model": GEN_MODEL,
                            "prompt_version": PROMPT_VERSION, "cache_key": key, "from_cache": from_cache,
                            "raw_text": text, "question": None, "reference_answer": None,
                            "outcome": "parse_error", "gold_chunk_id": None, "gold_title": None,
                            "batch": batch})
            drops["parse_error"] += 1
        for idx, item in enumerate(items):
            question = str(item.get("question", "")).strip() if isinstance(item, dict) else ""
            topic = str(item.get("topic", "")).strip() if isinstance(item, dict) else ""
            rec = {"type": "absent", "sid": f"b{batch}-i{idx}", "gold_chunk_id": None, "gold_title": None,
                   "model": GEN_MODEL, "prompt_version": PROMPT_VERSION, "cache_key": key,
                   "from_cache": from_cache, "raw_text": text, "question": question,
                   "reference_answer": None, "topic": topic, "batch": batch, "outcome": None}
            reason = check_question(question)
            if reason is None and (not topic or topic[0].upper() not in "MNOPQRSTUVWXYZ"):
                reason = "topic_not_m_to_z"
            if reason is None:
                terms = entity_terms(question, extra=[topic])
                if not terms:
                    reason = "no_entity_terms"
                else:
                    rec["checked_terms"] = terms
                    hits = [t for t in terms if corpus_hit(cur, t)]
                    if hits:
                        reason = f"corpus_match:{hits[0]}"
            rec["outcome"] = reason or "kept"
            if rec["outcome"] == "kept":
                kept.append(rec)
            else:
                drops[rec["outcome"].split(":")[0]] += 1
            records.append(rec)
        batch += 1
    return records, kept, drops


def run_near_miss(client, pool):
    """Returns (records, kept, drop_counts). Not verifiable automatically; flagged for human review."""
    records, kept, drops = [], [], Counter()
    for cid, title, content in pool:
        if len(kept) >= N_NEAR_MISS:
            break
        text, key, from_cache, obj = generate(client, messages(near_miss_prompt(title, content)))
        rec = {"type": "near_miss", "sid": str(cid), "gold_chunk_id": cid, "gold_title": title,
               "gold_chunk_text": content, "model": GEN_MODEL, "prompt_version": PROMPT_VERSION,
               "cache_key": key, "from_cache": from_cache, "raw_text": text, "question": None,
               "reference_answer": None, "outcome": None}
        if not isinstance(obj, dict):
            rec["outcome"] = "parse_error"
        else:
            question = str(obj.get("question", "")).strip()
            rec["question"] = question
            rec["reference_answer"] = str(obj.get("best_known_answer", "")).strip()
            rec["outcome"] = check_question(question) or "kept"
        if rec["outcome"] == "kept":
            rec["lexical_overlap"] = round(lexical_overlap(rec["question"], content), 4)
            rec["max_shared_run"] = longest_shared_run(rec["question"], content)
            kept.append(rec)
        else:
            drops[rec["outcome"]] += 1
        records.append(rec)
    return records, kept, drops


def generate(client, msgs):
    text, key, from_cache = client.chat(msgs, temperature=0.0)
    return text, key, from_cache, parse_json(text)


def finalize(kept_all):
    """Near-duplicate filter over the kept set (first occurrence wins), then stable ids and splits."""
    final, accepted_texts, dup_ids = [], [], set()
    for rec in kept_all:
        if any(is_near_duplicate(rec["question"], q) for q in accepted_texts):
            rec["outcome"] = "near_duplicate"
            dup_ids.add(id(rec))
        else:
            accepted_texts.append(rec["question"])
            final.append(rec)
    for rec in final:
        rec["id"] = f"{rec['type']}-{rec['sid']}"
        rec["split"] = split_for(rec["type"], rec["sid"])
    return final, dup_ids


def write_outputs(stage, records, final):
    csv_name, jsonl_name = OUTPUTS[stage]
    csv_path, jsonl_path = DOCS_DIR / csv_name, DOCS_DIR / jsonl_name
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["id", "batch", "split", "type", "question", "reference_answer", "gold_chunk_id", "gold_title",
               "gold_title_n_chunks", "gold_chunk_text", "lexical_overlap", "max_shared_run",
               "verdict", "edited_question", "note"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for rec in sorted(final, key=lambda r: r["id"]):
            typ = rec["type"]
            if typ == "absent":
                ref, gold_id, gold_title, gold_text, overlap, note = (
                    "NOT_IN_CORPUS (abstain expected)", "", "", "", "", "")
                n_chunks, shared = "", ""
            else:
                ref = rec["reference_answer"] or ""
                gold_id, gold_title = rec["gold_chunk_id"], rec["gold_title"]
                gold_text = rec["gold_chunk_text"][:GOLD_TEXT_CHARS]
                overlap = f"{rec['lexical_overlap']:.4f}"
                shared = rec["max_shared_run"]
                n_chunks = rec.get("gold_title_n_chunks", "")
                note = "needs_human_review: near-miss, answer not verified automatically" if typ == "near_miss" else ""
            writer.writerow({"id": rec["id"], "batch": rec.get("batch", ""), "split": rec["split"],
                             "type": typ, "question": rec["question"],
                             "reference_answer": ref, "gold_chunk_id": gold_id, "gold_title": gold_title,
                             "gold_title_n_chunks": n_chunks, "gold_chunk_text": gold_text,
                             "lexical_overlap": overlap, "max_shared_run": shared,
                             "verdict": "", "edited_question": "", "note": note})
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            rec.pop("gold_chunk_text", None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return csv_path, jsonl_path


def print_summary(stage, kept_by_type, drops, generated, dup_counts, client, paths):
    print("\n=== Summary (stage: %s) ===" % stage)
    for typ in sorted(set(generated) | set(kept_by_type)):
        final_typ = kept_by_type.get(typ, [])
        splits = Counter(r["split"] for r in final_typ)
        print(f"{typ}: generated={generated[typ]} kept={len(final_typ)} "
              f"dropped={dict(drops[typ])} near_duplicate={dup_counts[typ]}")
        print(f"  split: dev={splits['dev']} test={splits['test']}")
    for typ in sorted(kept_by_type):
        if typ in ("answerable", "near_miss"):
            print(f"lexical_overlap {typ}: {percentile_summary([r['lexical_overlap'] for r in kept_by_type[typ]])}")
    if kept_by_type.get("answerable"):
        print(f"max shared run (answerable): "
              f"{percentile_summary([r['max_shared_run'] for r in kept_by_type['answerable']])}")
    print(f"LLM HTTP requests sent (incl. retries): {client.http_calls}; cache hits: {client.cache_hits}")
    print(f"Long waits honored (>120s): {[round(w) for w in client.long_waits]}; "
          f"total_tokens this run: {client.tokens_used}")
    print(f"Wrote {paths[0]} and {paths[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-retry-wait", type=float, default=120.0,
                        help="honor Retry-After / rate-limit reset up to this many seconds (default 120)")
    parser.add_argument("--stage", choices=["answerable", "unanswerable", "all"], default="all")
    parser.add_argument("--offline", action="store_true",
                        help="use only cached LLM responses; a needed uncached response is an error")
    parser.add_argument("--allow-partial", action="store_true",
                        help="with --offline --stage answerable: use only the cached responses, skip the rest "
                             "(they become batch 2 later); writes questions_batch1.csv/jsonl with batch=1")
    args = parser.parse_args()
    if args.allow_partial and not (args.offline and args.stage == "answerable"):
        parser.error("--allow-partial requires --offline and --stage answerable")
    client = GroqClient(model=GEN_MODEL, max_retry_wait_s=args.max_retry_wait, offline=args.offline)
    conn = connect_eval_db()
    conn.set_session(readonly=True, autocommit=True)
    cur = conn.cursor()
    print(f"Database: {conn.get_dsn_parameters().get('dbname')} (read-only session); stage={args.stage}; "
          f"offline={args.offline}; allow_partial={args.allow_partial}")

    cur.execute("SELECT id, document_title, content FROM document_chunks "
                "WHERE length(content) >= %s ORDER BY id", (MIN_CHUNK_CHARS,))
    eligible = cur.fetchall()
    by_title = defaultdict(list)
    for row in eligible:
        by_title[row[1]].append(row)
    titles = sorted(by_title)
    print(f"Eligible chunks (length >= {MIN_CHUNK_CHARS}): {len(eligible)} across {len(titles)} titles")
    cur.execute("SELECT document_title, count(*) FROM document_chunks GROUP BY 1")
    title_n_chunks = dict(cur.fetchall())

    ans_titles, ans_sample = sample_answerable(by_title, titles)
    records, kept_all = [], []
    drops = defaultdict(Counter)
    generated = Counter()

    if args.stage in ("answerable", "all"):
        batch = None
        if args.allow_partial:
            batch = 1
            before = len(ans_sample)
            ans_sample = [(t, row) for t, row in ans_sample
                          if client.is_cached(messages(answerable_prompt(t, row[2])))]
            print(f"allow-partial: {len(ans_sample)} of {before} answerable samples are cached; "
                  f"{before - len(ans_sample)} not cached -> batch 2 later (not a drop)")
        recs, kept, drp = run_answerable(client, ans_sample, batch=batch)
        records += recs
        kept_all += kept
        drops["answerable"] += drp
        generated["answerable"] = len(recs)

    if args.stage in ("unanswerable", "all"):
        recs, kept_absent, drp = run_absent(client, cur)
        records += recs
        kept_all += kept_absent[:N_ABSENT]
        surplus = kept_absent[N_ABSENT:]          # not a quality drop; excluded from the set
        for rec in surplus:
            rec["outcome"] = "surplus_over_quota"
        drops["absent"] += drp
        generated["absent"] = len(recs)

        pool = sample_near_miss_pool(by_title, titles, ans_titles)
        recs, kept_near, drp = run_near_miss(client, pool)
        records += recs
        kept_all += kept_near[:N_NEAR_MISS]
        drops["near_miss"] += drp
        generated["near_miss"] = len(recs)

    for rec in records:
        if rec["type"] == "answerable":
            rec["gold_title_n_chunks"] = title_n_chunks.get(rec["gold_title"])
    final, dup_ids = finalize(kept_all)
    dup_counts = Counter(r["type"] for r in kept_all if id(r) in dup_ids)
    for rec in records:
        if id(rec) in dup_ids:
            drops[rec["type"]]["near_duplicate"] += 1
    kept_by_type = defaultdict(list)
    for rec in final:
        kept_by_type[rec["type"]].append(rec)

    stage_records = records
    stage_key = "batch1" if args.allow_partial else args.stage
    paths = write_outputs(stage_key, records, final)
    print_summary(stage_key, kept_by_type, drops, generated, dup_counts, client, paths)
    client.close()
    conn.close()


if __name__ == "__main__":
    try:
        main()
    except GroqAbort as exc:
        print(f"STOP: {exc}. No outputs written.", file=sys.stderr)
        sys.exit(2)
