# Enterprise Knowledge Explorer

> A production-grade **Retrieval-Augmented Generation (RAG)** system designed for scalable knowledge retrieval. The system combines **PostgreSQL + pgvector**, **Cross-Encoder reranking**, and **deterministic LLM prompting** to deliver high-precision responses while minimizing hallucinations.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-blue)
![pgvector](https://img.shields.io/badge/pgvector-Vector%20Search-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

# Highlights

* Production-style Retrieval-Augmented Generation (RAG) architecture
* Memory-safe streaming ingestion for large-scale datasets
* PostgreSQL + pgvector vector database
* Database-level metadata filtering
* Cross-Encoder reranking for high-precision retrieval
* Deterministic LLM prompting with hallucination guardrails
* Modular FastAPI + React architecture

---

# Demo

> 🚧 Architecture diagram and UI screenshots are currently being prepared.

The application currently supports:

* Semantic document retrieval
* Metadata-aware search
* Cross-Encoder reranking
* LLM-powered answer generation
* Source attribution
* REST API integration

---

# Why This Project?

Traditional RAG systems frequently rely solely on semantic vector search, which often retrieves documents that are semantically similar but not necessarily the most relevant.

This project explores how modern production RAG systems improve retrieval quality through a multi-stage retrieval pipeline. Rather than depending exclusively on embedding similarity, the system combines:

* Offline document preprocessing
* Metadata-aware filtering
* Approximate nearest neighbor search
* Cross-Encoder reranking
* Deterministic LLM prompting

The objective is to improve retrieval precision while maintaining low query latency and reducing hallucinated responses.

---

# System Architecture

The system follows a decoupled architecture consisting of two independent pipelines:

1. **Offline Ingestion Pipeline**
2. **Online Retrieval Pipeline**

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
-->F[Metadata Filter]

F
-->G[Vector Search]

G
-->H[Cross Encoder Reranker]

H
-->I[LLaMA 3 8B]

I
-->J[Final Answer]
```

Separating offline preprocessing from online inference allows the system to perform computationally expensive embedding generation only once while keeping query execution lightweight and responsive.

---

# Retrieval Pipeline

```
User Question
      │
      ▼
Metadata Filtering
      │
      ▼
Top-15 Vector Search
      │
      ▼
Cross-Encoder Reranking
      │
      ▼
Relevant Context Selection
      │
      ▼
Prompt Assembly
      │
      ▼
LLaMA 3 8B
      │
      ▼
Final Response
```

---

# Key Engineering Decisions

## Why PostgreSQL + pgvector?

Instead of relying on dedicated vector databases such as ChromaDB or FAISS, PostgreSQL was selected because it provides:

* ACID-compliant storage
* SQL querying capabilities
* Metadata filtering
* Easier production deployment
* Mature indexing support through pgvector

This allows structured filtering and vector search to coexist within a single database.

---

## Why Streaming Ingestion?

Wikipedia datasets are too large to load entirely into memory.

Using Hugging Face Dataset Streaming (`streaming=True`) enables the system to process documents sequentially without exhausting RAM or requiring large temporary storage.

---

## Why Recursive Character Chunking?

Large documents exceed transformer token limits.

Each document is divided into overlapping chunks using:

* Chunk Size: **800**
* Chunk Overlap: **100**

This preserves contextual continuity while maintaining embedding quality.

---

## Why Metadata Filtering?

Before vector similarity search, PostgreSQL filters documents by category:

```sql
WHERE category = %s
```

Filtering first dramatically reduces the number of vectors that must participate in cosine similarity computation, improving retrieval latency.

---

## Why Cross-Encoder Reranking?

Embedding similarity provides efficient candidate retrieval but does not always produce the most relevant ranking.

A local Cross-Encoder (`mixedbread-ai/mxbai-rerank-xsmall-v1`) independently evaluates each:

```
(Query, Document)
```

pair to generate an absolute relevance score.

Only documents exceeding the configured relevance threshold are forwarded to the language model.

---

## Why Deterministic Prompting?

Large language models may hallucinate when supplied with weak or irrelevant context.

To improve reliability, the system uses:

* Temperature = 0
* Strict prompt instructions
* Explicit fallback behavior

If no document passes the reranking threshold, the assistant returns an informative fallback response instead of generating unsupported information.

---

# Offline Ingestion Pipeline

The offline pipeline prepares the knowledge base before user queries are served.

### Streaming Dataset

Wikipedia articles are streamed directly from Hugging Face datasets.

The source is pinned so a run can be reproduced:

| Field    | Value                                        |
| -------- | -------------------------------------------- |
| Dataset  | `wikimedia/wikipedia`                        |
| Config   | `20231101.en`                                |
| Revision | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`  |

Progress is recorded per article batch in the `ingest_progress` table, so an interrupted run resumes instead of starting over.

### Document Chunking

Each article is divided into overlapping chunks using `RecursiveCharacterTextSplitter`.

### Embedding Generation

Each chunk is encoded using:

```
sentence-transformers/all-MiniLM-L6-v2
```

### Bulk Database Insertion

Embeddings are inserted into PostgreSQL using `execute_values`, significantly reducing insertion overhead compared to row-by-row operations.

---

# Online Retrieval Pipeline

When a user submits a question:

1. Metadata filtering narrows the search space.
2. PostgreSQL retrieves the Top-15 nearest vectors.
3. Cross-Encoder reranks retrieved candidates.
4. Only highly relevant contexts are selected.
5. LLaMA 3 generates the final answer using deterministic prompting.
6. Retrieved sources are returned alongside the generated response.

---

# Technology Stack

| Layer                | Technology                             |
| -------------------- | -------------------------------------- |
| Backend              | FastAPI, Uvicorn                       |
| Frontend             | React, Vite                            |
| Programming Language | Python                                 |
| Database             | PostgreSQL 17                          |
| Vector Search        | pgvector                               |
| Embedding Model      | sentence-transformers/all-MiniLM-L6-v2 |
| Reranker             | mixedbread-ai/mxbai-rerank-xsmall-v1   |
| LLM                  | LLaMA 3 8B                             |
| Inference Provider   | Groq SDK                               |

---

# Project Structure

```
RAG/
│
├── backend/
│   ├── main.py
│   ├── ingest.py
│   ├── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
└── README.md
```

---

# Quickstart (Docker)

Requires Docker with Compose. Starts PostgreSQL 17 + pgvector (schema applied from `backend/schema.sql`) and the FastAPI backend.

1. Set the database credentials. Compose reads them from a `.env` file at the repository root, and the backend reads them from `backend/.env`. Copy `backend/.env.example` to `backend/.env` and fill in `DB_PASSWORD` and `GROQ_API_KEY`. Use the same `DB_NAME`, `DB_USER` and `DB_PASSWORD` in a root `.env` as well.

2. Start the database:

```bash
docker compose up -d db
```

3. Ingest the Wikipedia sample (first 1000 articles of `wikimedia/wikipedia` `20231101.en`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`). Run it once; re-running needs `--reset`:

```bash
docker compose run --rm backend python ingest.py --limit 1000
```

   `--reset` truncates `document_chunks` before ingesting. Without it, ingestion aborts if the table already has rows.

4. Start the API:

```bash
docker compose up -d backend
```

Open `http://localhost:8000/docs`. Host port `5433` maps to the database.

> Not yet verified on a machine with Docker installed.

---

# Installation

## 1. Initialize PostgreSQL

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE document_chunks (
    id SERIAL PRIMARY KEY,
    document_title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384),
    category VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX ON document_chunks
USING hnsw (embedding vector_cosine_ops);
```

---

## 2. Backend Setup

Clone the repository:

```bash
git clone <repository-url>

cd RAG/backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure:

* Database credentials
* Groq API Key
* Environment variables

Run offline ingestion (default: 1000 articles of `wikimedia/wikipedia` `20231101.en`; `--reset` truncates the table first):

```bash
python ingest.py --limit 1000
```

To keep progress lines visible when the output is redirected to a log file, set `PYTHONUNBUFFERED=1` (Windows PowerShell: `$env:PYTHONUNBUFFERED=1`; Git Bash/Linux/macOS: `PYTHONUNBUFFERED=1 python ingest.py --limit 1000 > ingest.log 2>&1`). Without it, Python buffers stdout and the log can appear to stall.

Start the API:

```bash
uvicorn main:app --reload
```

---

## 3. Frontend Setup

```bash
cd frontend

npm install

npm run dev
```

Open:

```
http://localhost:5173
```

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

### Response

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

# Performance Optimizations

The system incorporates several optimizations to improve scalability and retrieval quality:

* Memory-safe streaming ingestion
* Bulk vector insertion
* HNSW approximate nearest neighbor indexing
* Database-level metadata filtering
* Cross-Encoder reranking
* Deterministic prompt engineering
* Local embedding generation

## Performance notes

* The reranker is loaded explicitly in `float32`. Its checkpoint is stored in `float16`, and `float16` inference on CPU measured ~17x slower in a single-question benchmark (15 pairs): 29 s vs 1.65 s.
* These measurements were taken on a CPU-only laptop with 4 cores and 8 GB RAM.
* Scores differ negligibly between `float16` and `float32` (max abs diff 0.0006 on 75 pairs from 5 dev questions), with identical rankings and top-3 results.

---

# Known Limitations

* **Corpus is a narrow slice.** The sample is the first 1000 articles in dump order, not a random sample. 916 of the 1000 titles begin with "A", so retrieval quality on other topics is untested.
* **Single category.** Every chunk is tagged `General Knowledge`, so metadata filtering is not exercised by the sample data.
* **Demo and evaluation databases differ.** The demo database (`rag_system`) holds an older, partial corpus of 8000 chunks over 139 titles. The evaluation database (`rag_eval`) holds the pinned 1000-article corpus described in `docs/evaluation/CORPUS.md`. Results from one do not transfer to the other.

# Future Improvements

Planned enhancements include:

* Hybrid Retrieval (BM25 + Dense Retrieval)
* Query Expansion
* Multi-vector Retrieval
* Multi-document upload
* Authentication & Authorization
* Redis caching
* Docker & Docker Compose
* Kubernetes deployment
* CI/CD pipeline
* Monitoring with Prometheus & Grafana
* Conversation memory
* Streaming response generation

---

# What I Learned

This project provided practical experience in:

* Retrieval-Augmented Generation (RAG)
* Vector databases
* PostgreSQL optimization
* Semantic search
* Cross-Encoder reranking
* Transformer embedding models
* Prompt engineering
* FastAPI backend development
* React frontend development
* Production-oriented system architecture

---

# License

This project is released under the MIT License.

---

# Acknowledgements

This project utilizes several outstanding open-source technologies:

* Hugging Face Transformers
* Sentence Transformers
* PostgreSQL
* pgvector
* FastAPI
* React
* Groq
* LLaMA 3

Their contributions to the open-source ecosystem have made this project possible.
