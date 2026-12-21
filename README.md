# Enterprise Knowledge Explorer

> A RAG demo over a 1,000-article English Wikipedia slice (PostgreSQL + pgvector HNSW, Sentence-BERT embeddings, a local Cross-Encoder reranker, and an LLM served by Groq).

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17.7-blue)
![pgvector](https://img.shields.io/badge/pgvector-0.8.1-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

# What this project does

The project is a small Retrieval-Augmented Generation (RAG) pipeline for answering questions from a fixed Wikipedia sample.

* Offline ingestion streams English Wikipedia articles, splits them into chunks, embeds each chunk, and stores it in PostgreSQL with pgvector.
* Online retrieval embeds the question, searches the top 15 nearest chunks with pgvector (HNSW, cosine distance), reranks those 15 pairs with a local Cross-Encoder, keeps the best 3, and sends them as context to an LLM served by Groq.
* The API returns the generated answer together with the retrieved sources and their relevance scores.

---

# System Architecture

```mermaid
flowchart LR

A[Wikipedia Dataset]
-->B[Streaming Loader]

B
-->C[Document Chunking]

C
-->D[Sentence Embedding]

D
-->E[(PostgreSQL + pgvector)]

User
-->F[Optional category filter]

F
-->G[Vector Search]

G
-->H[Cross Encoder Reranker]

H
-->I[LLM served by Groq]

I
-->J[Final Answer]
```

---

# Retrieval Pipeline

```
User Question
      │
      ▼
Optional category filter
      │
      ▼
Top-15 vector search
      │
      ▼
Cross-Encoder reranking
      │
      ▼
Top-3 context selection
      │
      ▼
Prompt assembly
      │
      ▼
LLM served by Groq
      │
      ▼
Final response + sources
```

---

# Key Engineering Decisions

## Why PostgreSQL + pgvector?

Instead of relying on dedicated vector databases such as ChromaDB or FAISS, PostgreSQL is used because it provides:

* ACID-compliant storage
* SQL querying capabilities
* Metadata filtering
* Mature indexing support through pgvector

This allows structured filtering and vector search to coexist within a single database.

---

## Why Streaming Ingestion?

Wikipedia datasets are too large to load entirely into memory.

Using Hugging Face Dataset Streaming (`streaming=True`) enables the system to process documents sequentially without exhausting RAM or requiring large temporary storage.

---

## Why Recursive Character Chunking?

Large documents exceed transformer token limits.

Each document is divided into overlapping chunks using `RecursiveCharacterTextSplitter`:

* Chunk size: **800** characters
* Chunk overlap: **100** characters

---

## Why Metadata Filtering?

If a `category` is supplied, the query adds `WHERE category = %s` to the vector search. With pgvector's approximate HNSW index, filters are typically applied after the index scan, so a very selective filter can return fewer than 15 rows (iterative index scans can mitigate this and are not used here). In the bundled sample every chunk has the same category (`General Knowledge`), so this path has not been exercised against varied data.

```sql
WHERE category = %s
```

---

## Why Cross-Encoder Reranking?

Embedding similarity provides efficient candidate retrieval but does not always produce the most relevant ranking.

A local Cross-Encoder (`mixedbread-ai/mxbai-rerank-xsmall-v1`) evaluates each `(query, document)` pair and produces an absolute relevance score (sigmoid output in `(0, 1)`). The top 3 scored pairs are forwarded to the LLM.

The reranker is loaded explicitly in `float32` (see Performance notes).

---

## Prompting and refusal behaviour

The LLM is called with a system prompt that tells it to answer using only the supplied context, with `temperature=0.0`. Each response also includes the retrieved sources with their reranker scores.

The effectiveness of this at reducing fabricated answers **has not been evaluated**.

`RELEVANCE_THRESHOLD = 0.0` is currently **not an effective refusal mechanism**: the reranker score is a sigmoid and is therefore always `> 0`, and the database always returns 15 candidates, so no document is ever filtered out on score. The code paths that return a fallback when no document passes the threshold exist but do not trigger with the current threshold. Calibrating a meaningful threshold is ongoing work.

---

# Offline Ingestion Pipeline

The offline pipeline prepares the knowledge base before user queries are served.

### Streaming Dataset

Wikipedia articles are streamed from Hugging Face datasets. The source is pinned so a run can be reproduced:

| Field    | Value                                        |
| -------- | -------------------------------------------- |
| Dataset  | `wikimedia/wikipedia`                        |
| Config   | `20231101.en`                                |
| Revision | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`  |

Progress is recorded per article batch in the `ingest_progress` table, so an interrupted run resumes instead of starting over.

### Document Chunking

Each article is divided into overlapping chunks using `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=100`).

### Embedding Generation

Each chunk is encoded with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).

### Bulk Database Insertion

Chunks and embeddings are inserted into PostgreSQL using `execute_values`.

---

# Online Retrieval Pipeline

When a user submits a question (`POST /ask`):

1. The question is embedded with `sentence-transformers/all-MiniLM-L6-v2`.
2. PostgreSQL retrieves the 15 nearest chunks (`ORDER BY embedding <=> query LIMIT 15`), optionally filtered by `category`.
3. The Cross-Encoder reranks the 15 `(question, chunk)` pairs.
4. The top 3 chunks are kept.
5. The chunks are passed as context to the LLM served by Groq.
6. The answer is returned together with the sources and their scores.

---

# Technology Stack

| Layer                | Technology                             |
| -------------------- | -------------------------------------- |
| Backend              | FastAPI, Uvicorn                       |
| Frontend             | React, Vite                            |
| Language             | Python 3.12                            |
| Database             | PostgreSQL 17.7 + pgvector 0.8.1       |
| Vector Search        | pgvector HNSW (cosine distance)        |
| Embedding Model      | sentence-transformers/all-MiniLM-L6-v2 |
| Reranker             | mixedbread-ai/mxbai-rerank-xsmall-v1   |
| LLM                  | Configured via `LLM_MODEL` (Groq API)  |

---

# LLM configuration

The answer model is read from the `LLM_MODEL` environment variable and served through the Groq API (`GROQ_API_KEY`).

The default value in the code is `llama-3.1-8b-instant`. That default may no longer be served by Groq (it returned HTTP 404 when tried), so **set `LLM_MODEL` explicitly** in `backend/.env`. This repository was developed and tested with `qwen/qwen3.8-27b`. Use a model that your Groq account can access.

The default in the code has not been changed.

---

# Project Structure

```
RAG/
├── backend/
│   ├── main.py              # FastAPI app, POST /ask
│   ├── rag_core.py          # retrieval path: embed -> HNSW -> rerank -> top-3
│   ├── ingest.py            # offline Wikipedia ingestion
│   ├── schema.sql           # document_chunks + ingest_progress tables + HNSW index
│   ├── requirements.txt
│   ├── Dockerfile           # not yet verified
│   ├── .env.example
│   ├── eval/                # evaluation and latency tooling (read-only on rag_eval)
│   └── tests/               # pytest suite (network blocked)
├── docker-compose.yml       # not yet verified
├── docs/
│   └── evaluation/          # CORPUS.md, question sets
├── frontend/                # React + Vite UI
├── requirements-dev.txt     # pytest, httpx
├── LICENSE
└── README.md
```

---

# Quickstart (without Docker)

Prerequisites: PostgreSQL 17 with the pgvector extension (tested with PostgreSQL 17.7 and pgvector 0.8.1), Python 3.12, Node.js.

## 1. Initialize the database

Create a database and apply the schema:

```bash
psql -U <user> -d <db> -f backend/schema.sql
```

## 2. Backend

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Configure:

```bash
cp .env.example .env
```

Fill in `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `GROQ_API_KEY`, and `LLM_MODEL` in `backend/.env`.

Ingest the Wikipedia sample (streams the first 1000 articles of `wikimedia/wikipedia` `20231101.en`). **This step needs network access to Hugging Face.** Re-running requires `--reset`, which truncates `document_chunks` and `ingest_progress` first:

```bash
python ingest.py --limit 1000
```

To keep progress lines visible when output is redirected to a log file, set `PYTHONUNBUFFERED=1` (Windows PowerShell: `$env:PYTHONUNBUFFERED=1`; Git Bash/Linux/macOS: `PYTHONUNBUFFERED=1 python ingest.py --limit 1000 > ingest.log 2>&1`).

Start the API:

```bash
uvicorn main:app --reload
```

`POST /ask` needs a valid `GROQ_API_KEY` and a `LLM_MODEL` your Groq account can access.

## 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Docker (untested)

`docker-compose.yml` and `backend/Dockerfile` are included but not yet verified.

---

# Tests

`requirements-dev.txt` lists only the test dependencies (`pytest`, `httpx`); it does not include `requirements.txt`, so install both. From the `backend` directory, with the backend virtual environment active:

```bash
pip install -r requirements.txt -r ../requirements-dev.txt
pytest -q
```

The suite has 18 offline tests. Database and network access are blocked during tests. The first run can take tens of seconds because of heavy imports.

---

# REST API

## POST `/ask`

### Request

```json
{
  "question": "What is Anarchism?",
  "category": "General Knowledge"
}
```

`category` is optional.

### Response

Example response (illustrative; values are not a recorded output):

```json
{
  "answer": "Anarchism is a political philosophy and movement that is skeptical of all justifications for authority...",
  "sources": [
    {
      "document_title": "Anarchism",
      "content": "Anarchism is a political philosophy...",
      "relevance_score": 0.854
    }
  ]
}
```

---

# Performance notes

* The reranker is loaded explicitly in `float32`. Its checkpoint is stored in `float16`, and `float16` inference on CPU measured ~17x slower in a single-question benchmark (15 pairs): 29 s vs 1.65 s.
* These measurements were taken on a CPU-only laptop with 4 cores and 8 GB RAM.
* Scores differ negligibly between `float16` and `float32` (max abs diff 0.0006 on 75 pairs from 5 dev questions), with identical rankings and top-3 results.
* Median retrieval latency is about 2.1 s (query embedding + HNSW search + cross-encoder rerank of 15 candidates; 15 measurements = 5 dev questions x 3 runs; CPU-only 4-core laptop, 8 GB RAM; excludes the LLM call).

---

# Status and known limitations

* **Corpus is a narrow slice.** The sample is the first 1,000 articles in dump order, not a random sample. 916 of the 1,000 titles begin with "A", so retrieval quality on other topics is untested.
* **Single category.** Every chunk is tagged `General Knowledge`, so the metadata filter has not been verified against varied data.
* **Very short chunks / heading noise.** Many chunks are just section headings (about 1,511 chunks are shorter than 50 characters); they carry little content.
* **Blocking handler.** `/ask` is declared `async` but calls blocking code (embedding, DB, reranker, LLM), so concurrency is poor.
* **One DB connection per request.** Each `/ask` request opens and closes its own PostgreSQL connection.
* **Quickstart not verified end-to-end on a clean machine.** The steps above were exercised on the development machine; a fresh-machine run has not been done.
* **Evaluation in progress.** No accuracy results are available yet.
* **Evaluation corpus vs. local demo.** The evaluation scripts only target a separate database, `rag_eval`, which holds the pinned 1,000-article corpus described in `docs/evaluation/CORPUS.md`. The author's local demo database holds a different, smaller corpus, so evaluation results apply only to `rag_eval`.

---

# Future Improvements

* Calibrate the reranker relevance threshold so low-relevance context can be refused
* Hybrid retrieval (BM25 + dense retrieval)
* Query expansion
* Conversation memory
* Streaming response generation
* Authentication and authorization
* Verified Docker setup
* CI/CD pipeline and monitoring

---

# Data source and attribution

The sample corpus is the first 1,000 articles of `wikimedia/wikipedia`, config `20231101.en`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. The article text comes from English Wikipedia and is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).

---

# License

This project is released under the MIT License (see `LICENSE`).

---

# Acknowledgements

* Hugging Face Transformers and Datasets
* Sentence Transformers
* PostgreSQL and pgvector
* FastAPI
* React
* Groq
