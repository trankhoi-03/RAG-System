"""Phase B1: build the candidate question set from rag_eval.

Read-only on the database (connect_eval_db + readonly session). Generation uses the
throttled, cached Groq client in groq_client.py. If the LLM fails after its retries,
GroqAbort stops the run and no outputs are written.

Run from backend/:  python -m eval.build_questions
"""
import argparse
import csv
import difflib
import json
import math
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
CSV_PATH = DOCS_DIR / "questions_candidates.csv"
JSONL_PATH = DOCS_DIR / "questions_generation.jsonl"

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


def generate(client, messages):
    text, key, from_cache = client.chat(messages, temperature=0.0)
    return text, key, from_cache, parse_json(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-retry-wait", type=float, default=120.0,
                        help="honor Retry-After up to this many seconds (default 120; at most 3 waits "
                             "above 120s per run, then STOP)")
    args = parser.parse_args()
    client = GroqClient(model=GEN_MODEL, max_retry_wait_s=args.max_retry_wait)
    conn = connect_eval_db()
    conn.set_session(readonly=True, autocommit=True)
    cur = conn.cursor()
    print(f"Database: {conn.get_dsn_parameters().get('dbname')} (read-only session)")

    cur.execute("SELECT id, document_title, content FROM document_chunks "
                "WHERE length(content) >= %s ORDER BY id", (MIN_CHUNK_CHARS,))
    eligible = cur.fetchall()
    by_title = defaultdict(list)
    for row in eligible:
        by_title[row[1]].append(row)
    titles = sorted(by_title)
    print(f"Eligible chunks (length >= {MIN_CHUNK_CHARS}): {len(eligible)} across {len(titles)} titles")

    records = []   # every generated candidate, kept or dropped
    drop_counts = {k: Counter() for k in ("answerable", "absent", "near_miss")}
    generated = Counter()

    # ---- Step 6: answerable candidates --------------------------------------------------
    rng = random.Random(SEED)
    ans_titles = rng.sample(titles, N_ANSWERABLE)   # uniform over eligible titles, one chunk each
    ans_sample = [(t, rng.choice(by_title[t])) for t in ans_titles]
    kept_answerable = []
    for title, (cid, _title, content) in ans_sample:
        text, key, from_cache, obj = generate(client, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": answerable_prompt(title, content)}])
        generated["answerable"] += 1
        rec = {"type": "answerable", "gold_chunk_id": cid, "gold_title": title,
               "model": GEN_MODEL, "prompt_version": PROMPT_VERSION, "cache_key": key,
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
            reason = check_question(question)
            rec["outcome"] = reason or "kept"
        if rec["outcome"] == "kept":
            rec["lexical_overlap"] = round(lexical_overlap(rec["question"], content), 4)
            rec["max_shared_run"] = longest_shared_run(rec["question"], content)
            rec["gold_chunk_text"] = content
            kept_answerable.append(rec)
        else:
            drop_counts["answerable"][rec["outcome"]] += 1
        records.append(rec)

    # ---- Step 7a: absent-topic candidates (verified by ILIKE) ----------------------------
    kept_absent = []
    batch = 0
    while len(kept_absent) < N_ABSENT and batch < ABSENT_MAX_BATCHES:
        letters = LETTER_GROUPS[batch % len(LETTER_GROUPS)]
        text, key, from_cache, obj = generate(client, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": absent_prompt(batch, letters)}])
        items = obj.get("items") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            items = []
            records.append({"type": "absent", "model": GEN_MODEL, "prompt_version": PROMPT_VERSION,
                            "cache_key": key, "from_cache": from_cache, "raw_text": text,
                            "question": None, "reference_answer": None, "outcome": "parse_error",
                            "gold_chunk_id": None, "gold_title": None, "batch": batch})
            drop_counts["absent"]["parse_error"] += 1
        for item in items:
            generated["absent"] += 1
            question = str(item.get("question", "")).strip() if isinstance(item, dict) else ""
            topic = str(item.get("topic", "")).strip() if isinstance(item, dict) else ""
            rec = {"type": "absent", "gold_chunk_id": None, "gold_title": None,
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
                    hits = [t for t in terms if corpus_hit(cur, t)]
                    if hits:
                        reason = f"corpus_match:{hits[0]}"
                    rec["checked_terms"] = terms
            rec["outcome"] = reason or "kept"
            if rec["outcome"] == "kept":
                kept_absent.append(rec)
            else:
                drop_counts["absent"][rec["outcome"].split(":")[0]] += 1
            records.append(rec)
        batch += 1

    # ---- Step 7b: near-miss candidates (not verifiable; flagged for human review) -------
    ans_title_set = set(ans_titles)
    nm_titles = [t for t in titles if t not in ans_title_set]
    rng_nm = random.Random(SEED)
    nm_pool = [rng_nm.choice(by_title[t]) for t in rng_nm.sample(nm_titles, NEAR_MISS_POOL)]
    kept_near = []
    for cid, title, content in nm_pool:
        if len(kept_near) >= N_NEAR_MISS:
            break
        text, key, from_cache, obj = generate(client, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": near_miss_prompt(title, content)}])
        generated["near_miss"] += 1
        rec = {"type": "near_miss", "gold_chunk_id": cid, "gold_title": title, "gold_chunk_text": content,
               "model": GEN_MODEL, "prompt_version": PROMPT_VERSION, "cache_key": key,
               "from_cache": from_cache, "raw_text": text, "question": None,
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
            kept_near.append(rec)
        else:
            drop_counts["near_miss"][rec["outcome"]] += 1
        records.append(rec)

    # ---- Filter: near-duplicates across all kept questions (first occurrence wins) -----
    kept_all = kept_answerable + kept_absent[:N_ABSENT] + kept_near[:N_NEAR_MISS]
    final, accepted_questions = [], []
    for rec in kept_all:
        if any(is_near_duplicate(rec["question"], q) for q in accepted_questions):
            rec["outcome"] = "near_duplicate"
            drop_counts[rec["type"]]["near_duplicate"] += 1
        else:
            accepted_questions.append(rec["question"])
            final.append(rec)
    # Records dropped at the duplicate step must be marked in the JSONL too.
    dup_ids = {id(r) for r in kept_all} - {id(r) for r in final}
    for rec in records:
        if id(rec) in dup_ids:
            rec["outcome"] = "near_duplicate"
    # Absent items beyond the quota are not dropped for a quality reason; mark them as surplus.
    surplus = kept_absent[N_ABSENT:]
    for rec in surplus:
        rec["outcome"] = "surplus_over_quota"

    # ---- Step 8: splits (50/50 per type, seed 42, fixed before any human review) --------
    by_type = defaultdict(list)
    for rec in final:
        by_type[rec["type"]].append(rec)
    prefix = {"answerable": "ans", "absent": "abs", "near_miss": "nm"}
    for typ, items in by_type.items():
        shuffled = items[:]
        random.Random(SEED).shuffle(shuffled)
        n_dev = math.ceil(len(shuffled) / 2)
        dev_ids = {id(r) for r in shuffled[:n_dev]}
        for i, rec in enumerate(items, 1):
            rec["id"] = f"{prefix[typ]}-{i:03d}"
            rec["split"] = "dev" if id(rec) in dev_ids else "test"

    # ---- Step 9: write outputs -----------------------------------------------------------
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["id", "split", "type", "question", "reference_answer", "gold_chunk_id", "gold_title",
               "gold_chunk_text", "lexical_overlap", "verdict", "edited_question", "note"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for rec in sorted(final, key=lambda r: r["id"]):
            typ = rec["type"]
            if typ == "absent":
                ref = "NOT_IN_CORPUS (abstain expected)"
                gold_id = gold_title = gold_text = overlap = ""
                note = ""
            else:
                ref = rec["reference_answer"] or ""
                gold_id, gold_title = rec["gold_chunk_id"], rec["gold_title"]
                gold_text = rec["gold_chunk_text"][:GOLD_TEXT_CHARS]
                overlap = f"{rec['lexical_overlap']:.4f}"
                note = "needs_human_review: near-miss, answer not verified automatically" if typ == "near_miss" else ""
            writer.writerow({"id": rec["id"], "split": rec["split"], "type": typ, "question": rec["question"],
                             "reference_answer": ref, "gold_chunk_id": gold_id, "gold_title": gold_title,
                             "gold_chunk_text": gold_text, "lexical_overlap": overlap,
                             "verdict": "", "edited_question": "", "note": note})

    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            rec.pop("gold_chunk_text", None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- Summary -------------------------------------------------------------------------
    print("\n=== Summary ===")
    for typ in ("answerable", "absent", "near_miss"):
        kept_n = len(by_type[typ])
        print(f"{typ}: generated={generated[typ]} kept={kept_n} dropped={dict(drop_counts[typ])}")
        splits = Counter(r["split"] for r in by_type[typ])
        print(f"  split: dev={splits['dev']} test={splits['test']}")
    for typ in ("answerable", "near_miss"):
        ov = [r["lexical_overlap"] for r in by_type[typ]]
        print(f"lexical_overlap {typ}: {percentile_summary(ov)}")
    print(f"max shared run (answerable): {percentile_summary([r['max_shared_run'] for r in by_type['answerable']])}")
    print(f"LLM HTTP requests sent (incl. retries): {client.http_calls}; cache hits: {client.cache_hits}")
    print(f"Long waits honored (>120s): {[round(w) for w in client.long_waits]}; "
          f"total_tokens this run: {client.tokens_used}")
    print(f"Wrote {CSV_PATH} and {JSONL_PATH}")
    client.close()
    conn.close()


if __name__ == "__main__":
    try:
        main()
    except GroqAbort as exc:
        print(f"STOP: {exc}. No outputs written.", file=sys.stderr)
        sys.exit(2)
