# Evaluation corpus

This document describes the corpus used for evaluation: the `rag_eval` database.
The original demo corpus lives in `rag_system` and is kept only for comparison.

## Source

| Field | Value |
|---|---|
| Dataset | `wikimedia/wikipedia` |
| Config | `20231101.en` |
| Revision (commit) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |
| Split | `train` (41 parquet shards for this config; streamed) |
| Articles ingested | 1,000 (first 1,000 rows of the stream) |

## Ingest

| Field | Value |
|---|---|
| Script | `backend/ingest.py` (`python ingest.py --limit 1000 --reset`) |
| Ingest date | 2026-12-15 |
| Ingest duration | 1,905.4 s (about 31.8 min) |
| Throughput | 21.8 chunks/s (41,523 chunks this run) |
| Exit status | 0 |
| Chunking | `RecursiveCharacterTextSplitter`, chunk_size=800, chunk_overlap=100 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, dim 384 |
| Vector index | HNSW, `vector_cosine_ops`, created with the schema before ingest |
| Category tag | `General Knowledge` (all rows) |

The run was a fresh `--reset` followed by one resumed run. A 20-article test run
(1,278 chunks, 81.0 s) was done first, then `ingest.py --limit 1000` resumed from
the recorded progress. The resume path was exercised, and the final progress
record matches the row count (1,000 articles, 42,801 chunks).

## Corpus statistics (`rag_eval.document_chunks`, read-only)

| Metric | Value |
|---|---|
| Rows (chunks) | 42,801 |
| Distinct titles | 1,000 |
| Chunks per title: min / median / max | 1 / 31.5 / 226 |
| Chunk length (chars): min / median / avg / p95 / max | 3 / 616 / 558 / 798 / 800 |
| NULL embeddings | 0 |
| Embedding dimension | 384 |
| Categories | General Knowledge: 42,801 |
| IDs | 1 to 42,801, no gaps |
| Indexes | `document_chunks_pkey` (btree), `document_chunks_embedding_idx` (hnsw, vector_cosine_ops) |
| `ingest_progress` | `wikimedia/wikipedia` / `20231101.en` / revision above / 1,000 articles / 42,801 chunks |

Titles come from the start of the dump in the stream order. Of the 1,000 titles,
916 begin with "A", so the eval corpus is a narrow, alphabetically clustered slice of
Wikipedia. Questions written against it should reflect that.

## Short chunks and duplicates (`rag_eval`, read-only)

| Check | Result |
|---|---|
| Chunks with length < 50 chars | 1,511 (3.53%) |
| Chunks with length < 100 chars | 1,709 (3.99%) |
| Chunks with length < 200 chars | 4,354 (10.17%) |
| Chunks with length < 20 chars | 913 |
| Duplicate `(document_title, content)` groups | 0 |

Five random chunks under 20 characters (sampled with `ORDER BY random()`):

| id | document_title | length | content |
|---|---|---|---|
| 10499 | Anxiety | 8 | `Genetics` |
| 24969 | Ibn al-Haytham | 19 | `Other contributions` |
| 2805 | Analysis of variance | 8 | `Cautions` |
| 3216 | Bitumen | 10 | `Modern use` |
| 42443 | Anthem | 11 | `Flag anthem` |

These short chunks are mostly section headings that the splitter emitted on their own.
They carry no answerable content and should not be used as gold passages.

## Comparison: `rag_system` (demo corpus, not used for evaluation)

| Metric | rag_system |
|---|---|
| Rows (chunks) | 8,000 |
| Distinct titles | 139 |
| Chunks per title: min / median / max | 1 / 47 / 197 |
| Chunk length (chars): min / median / avg / max | 4 / 601 / 553 / 800 |
| IDs | 1 to 8,000, no gaps |
| Categories | General Knowledge: 8,000 |
| First-inserted titles | Anarchism, Autism, Albedo, A, Alabama, Achilles, ... |
| Title initial letter | all 139 titles begin with "A" |

The 8,000-row count is exactly 32 × 250 (the ingest batch size). That fits an
interrupted run that stopped at a batch boundary, but a complete run with an empty
final buffer would give the same number, so this is not proven. The git history of
`backend/ingest.py` (all branches) has no chunk cap or limit that would produce 139
titles. The most likely origin is an earlier, unpinned ingest of the old `wikipedia`
script dataset (`20220301.en`), which datasets 5.x can no longer load, so it cannot be
re-run as-is. This origin is not verified.

`rag_system` was not modified by any step in this work.
